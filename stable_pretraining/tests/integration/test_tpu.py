"""Integration test: train, checkpoint and resume on a real Google TPU.

Skipped unless ``torch_tpu`` reports a TPU. Run on a Cloud TPU VM with:
    pytest stable_pretraining/tests/integration/test_tpu.py -v -s -m tpu

The multi-chip test re-runs this file as the worker script.
"""

import os
import shlex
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
from stable_pretraining.utils.tpu import TPUAccelerator

pytestmark = pytest.mark.tpu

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
            "accelerator": "tpu",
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


# Runs first: the in-process tests below leave this process holding a chip.
@pytest.mark.parametrize("launcher", ["python", "torchrun"])
def test_multi_chip_ddp(tmp_path, launcher):
    chips = torch.accelerator.device_count()
    if chips < 2:
        pytest.skip("needs more than one TPU chip")
    env, cmd = dict(os.environ), [sys.executable]
    if launcher == "torchrun":
        launch_env = subprocess.run(
            [sys.executable, "-m", "torch.tpu.distributed"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        env.update(kv.split("=", 1) for kv in shlex.split(launch_env))
        cmd += ["-m", "torch.distributed.run", f"--nproc_per_node={chips}"]
    result = subprocess.run(
        cmd + [__file__, str(tmp_path), str(chips)],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    assert result.stdout.count("TPU_DDP_OK") == chips
    (run_dir,) = (tmp_path / "spt_cache" / "runs").glob("*/*/*")
    assert (run_dir / "checkpoints" / "last.ckpt").is_file()


@pytest.mark.parametrize("precision", ["32-true", "bf16-mixed"])
def test_fit_checkpoint_and_resume(tmp_path, precision):
    spt.set(cache_dir=str(tmp_path / "spt_cache"))

    first = _make_manager(max_epochs=1, precision=precision)
    first()
    assert isinstance(first._trainer.accelerator, TPUAccelerator)
    assert first._trainer.strategy.root_device.type == "tpu"
    steps = first._trainer.global_step
    assert steps > 0

    last_ckpt = first._run_dir / "checkpoints" / "last.ckpt"
    second = _make_manager(max_epochs=2, precision=precision, ckpt_path=last_ckpt)
    second()
    assert second._trainer.global_step == 2 * steps


def _eigh(x):
    return torch.linalg.eigh(x @ x.T)[0]


def _slogdet(x):
    return torch.linalg.slogdet(x @ x.T)[1]


def _smooth_l1(x):
    return nn.functional.smooth_l1_loss(x, x.flip(0))


def _huber(x):
    return nn.functional.huber_loss(x, x.flip(0))


def _antialias_resize_backward(x):
    x = x.reshape(1, 1, 16, 16).requires_grad_()
    out = nn.functional.interpolate(x, size=8, mode="bicubic", antialias=True)
    out.sum().backward()
    return x.grad


def _batch_norm_stats(x):
    return torch.batch_norm_stats(x, 1e-5)[0]


# Known torch_tpu gaps listed in docs/source/tpu.rst. When one of these starts
# to pass, the strict xfail fails: remove it here and from the docs table.
@pytest.mark.parametrize(
    "op",
    [
        _eigh,
        _slogdet,
        _smooth_l1,
        _huber,
        _antialias_resize_backward,
        _batch_norm_stats,
    ],
)
@pytest.mark.xfail(strict=True, raises=(RuntimeError, NotImplementedError))
def test_known_torch_tpu_gap(op):
    op(torch.randn(16, 16, device="tpu")).cpu()


if __name__ == "__main__":
    spt.set(cache_dir=os.path.join(sys.argv[1], "spt_cache"))
    manager = _make_manager(1, "bf16-mixed", devices=int(sys.argv[2]))
    manager()
    trainer = manager._trainer
    assert trainer.world_size == int(sys.argv[2])
    assert trainer.global_step > 0
    print(f"TPU_DDP_OK rank={trainer.global_rank}", flush=True)
