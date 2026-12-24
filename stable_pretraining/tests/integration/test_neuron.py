"""Integration test: train, checkpoint and resume on real AWS Trainium.

Skipped unless ``torch-neuronx`` reports a device. Run on a Trn2/Trn3 host with:
    pytest stable_pretraining/tests/integration/test_neuron.py -v -s -m neuron

The multi-device test re-runs this file as the worker script.
"""

import copy
import os
import subprocess
import sys

import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset

import stable_pretraining as spt
from stable_pretraining import forward
from stable_pretraining.manager import Manager
from stable_pretraining.methods.lambda_jepa.forward import _generator_device
from stable_pretraining.methods.lambda_jepa.loss import SACRegLoss
from stable_pretraining.methods.lejepa import SlicedEppsPulley
from stable_pretraining.methods.levljepa.loss import _SlicedGaussianRegularizer
from stable_pretraining.methods.lpjepa.loss import RDMReg
from stable_pretraining.methods.subjepa.loss import SubJEPALoss
from stable_pretraining.utils.neuron import NeuronAccelerator

pytestmark = pytest.mark.neuron

EMBED_DIM = 64
NUM_CLASSES = 10


class FakeDataset(Dataset):
    """Tiny deterministic image dataset."""

    def __init__(self, num_samples=64, image_size=32):
        g = torch.Generator().manual_seed(0)
        self.images = torch.randn(num_samples, 3, image_size, image_size, generator=g)
        self.labels = torch.randint(0, NUM_CLASSES, (num_samples,), generator=g)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return {"image": self.images[idx], "label": self.labels[idx]}


def _make_manager(max_epochs, precision, ckpt_path=None, devices=1):
    module = spt.Module(
        backbone=nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(16, EMBED_DIM),
        ),
        classifier=nn.Linear(EMBED_DIM, NUM_CLASSES),
        forward=forward.supervised,
        supervised_loss=nn.CrossEntropyLoss(),
        optim={"optimizer": {"type": "Adam", "lr": 1e-3}},
    )
    loader = DataLoader(FakeDataset(), batch_size=8, drop_last=True, num_workers=0)
    trainer = OmegaConf.create(
        {
            "_target_": "lightning.Trainer",
            "max_epochs": max_epochs,
            "accelerator": "neuron",
            "devices": devices,
            "precision": precision,
            "enable_checkpointing": False,
            "enable_progress_bar": False,
            "enable_model_summary": False,
            "num_sanity_val_steps": 0,
            "logger": False,
        }
    )
    return Manager(
        trainer=trainer,
        module=module,
        data=spt.data.DataModule(train=loader),
        seed=42,
        ckpt_path=ckpt_path,
    )


# Runs first: the in-process tests below leave this process holding the devices.
@pytest.mark.parametrize("launcher", ["python", "torchrun"])
def test_multi_device_ddp(tmp_path, launcher):
    # counted in a child process so that this one does not claim the devices
    count = "import torch; print(torch.accelerator.device_count())"
    out = subprocess.check_output([sys.executable, "-c", count], text=True)
    devices = min(int(out.split()[-1]), 2)
    if devices < 2:
        pytest.skip("needs more than one Neuron device")
    cmd = [sys.executable]
    if launcher == "torchrun":
        cmd += ["-m", "torch.distributed.run", f"--nproc_per_node={devices}"]
    result = subprocess.run(
        cmd + [__file__, str(tmp_path), str(devices)],
        capture_output=True,
        text=True,
        timeout=1800,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    assert result.stdout.count("NEURON_DDP_OK") == devices


@pytest.mark.parametrize("precision", ["32-true", "bf16-mixed"])
def test_fit_checkpoint_and_resume(tmp_path, precision):
    spt.set(cache_dir=str(tmp_path / "spt_cache"))

    first = _make_manager(max_epochs=1, precision=precision)
    first()
    assert isinstance(first._trainer.accelerator, NeuronAccelerator)
    assert first._trainer.strategy.root_device.type == "neuron"
    steps = first._trainer.global_step
    assert steps > 0

    last_ckpt = first._run_dir / "checkpoints" / "last.ckpt"
    second = _make_manager(max_epochs=2, precision=precision, ckpt_path=last_ckpt)
    second()
    assert second._trainer.global_step == 2 * steps


def test_sigreg_matches_cpu():
    """SIGReg draws the same projections on Neuron, so loss and gradient agree."""
    reg = SlicedEppsPulley(num_slices=64)
    results = []
    for device in ("cpu", "neuron"):
        x = torch.randn(32, 16, generator=torch.Generator().manual_seed(0))
        x = x.to(device).requires_grad_()
        loss = copy.deepcopy(reg).to(device)(x)
        loss.backward()
        results.append((loss.detach().cpu(), x.grad.cpu()))
    for cpu, on_device in zip(*results):
        torch.testing.assert_close(on_device, cpu, rtol=1e-3, atol=1e-4)


def _sacreg(reg, x):
    # λ-JEPA seeds a CPU generator on Neuron (_generator_device).
    device = _generator_device(x.device)
    return reg(x, torch.Generator(device=device).manual_seed(0))


def _subjepa(reg, x):
    return reg(x[:, 1:] * 0.9, x[:, 1:].detach(), x)["loss"]


@pytest.mark.parametrize(
    "make,call,shape",
    [
        (
            lambda: RDMReg(num_slices=32, p=1.0),
            lambda reg, x: reg(x, x.flip(0)),
            (16, 64),
        ),
        (
            lambda: RDMReg(num_slices=32, p=2.0),
            lambda reg, x: reg(x, x.flip(0)),
            (16, 64),
        ),
        (
            lambda: RDMReg(num_slices=32, p=0.5),
            lambda reg, x: reg(x, x.flip(0)),
            (16, 64),
        ),
        (lambda: SACRegLoss(slice_dim=16), _sacreg, (16, 64)),
        (
            lambda: _SlicedGaussianRegularizer(32, 17, False, 3),
            lambda reg, x: reg(x),
            (16, 64),
        ),
        (lambda: SubJEPALoss(num_projections=16), _subjepa, (4, 3, 192)),
    ],
    ids=["lpjepa-p1", "lpjepa-p2", "lpjepa-p0.5", "sacreg", "levljepa", "subjepa"],
)
def test_seeded_regularizers_match_cpu(make, call, shape):
    """Seeded draws happen on CPU on Neuron, so loss and gradient agree with CPU."""
    reg = make()
    results = []
    for device in ("cpu", "neuron"):
        x = torch.randn(*shape, generator=torch.Generator().manual_seed(0))
        x = x.to(device).requires_grad_()
        loss = call(copy.deepcopy(reg).to(device).train(), x)
        loss.backward()
        results.append((loss.detach().cpu(), x.grad.cpu()))
    for cpu, on_device in zip(*results):
        torch.testing.assert_close(on_device, cpu, rtol=1e-3, atol=1e-4)


if __name__ == "__main__":
    spt.set(cache_dir=os.path.join(sys.argv[1], "spt_cache"))
    manager = _make_manager(1, "bf16-mixed", devices=int(sys.argv[2]))
    manager()
    trainer = manager._trainer
    assert trainer.world_size == int(sys.argv[2])
    assert trainer.global_step > 0
    print(f"NEURON_DDP_OK rank={trainer.global_rank}", flush=True)
