"""Integration test: train, checkpoint and resume on a real Google TPU.

Skipped unless ``torch_tpu`` reports a TPU. Run on a Cloud TPU VM with:
    pytest stable_pretraining/tests/integration/test_tpu.py -v -s -m tpu
"""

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


def _make_manager(max_epochs, precision):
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
            "devices": 1,
            "precision": precision,
            "enable_checkpointing": False,
            "enable_progress_bar": False,
            "enable_model_summary": False,
            "num_sanity_val_steps": 0,
            "logger": False,
        }
    )
    return Manager(
        trainer=trainer, module=module, data=spt.data.DataModule(train=loader), seed=42
    )


@pytest.mark.parametrize("precision", ["32-true", "bf16-mixed"])
def test_fit_checkpoint_and_resume(tmp_path, monkeypatch, precision):
    # A fixed SLURM_JOB_ID makes both runs resolve to the same run_dir.
    monkeypatch.setenv("SLURM_JOB_ID", "99999")
    monkeypatch.delenv("SLURM_ARRAY_TASK_ID", raising=False)
    spt.set(cache_dir=str(tmp_path / "spt_cache"))

    first = _make_manager(max_epochs=1, precision=precision)
    first()
    assert isinstance(first._trainer.accelerator, TPUAccelerator)
    assert first._trainer.strategy.root_device.type == "tpu"

    last_ckpt = first._run_dir / "checkpoints" / "last.ckpt"
    steps = torch.load(last_ckpt, map_location="cpu", weights_only=False)["global_step"]
    assert steps > 0

    second = _make_manager(max_epochs=2, precision=precision)
    second()
    assert second._run_dir == first._run_dir
    ckpt = torch.load(last_ckpt, map_location="cpu", weights_only=False)
    assert ckpt["global_step"] == 2 * steps
