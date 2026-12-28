"""Whole training runs through ``Manager``, with and without automatic speedups."""

import lightning as pl
import pytest
import torch
from loguru import logger
from torch.utils.data import DataLoader

import stable_pretraining as spt
from stable_pretraining.data import auto_loader, gpu_transforms as gt
from stable_pretraining.utils import safe_compile

pytestmark = pytest.mark.unit


class Samples(spt.data.Dataset):
    """Random vectors, shifted by a random transform when ``noise`` is set."""

    def __init__(self, n=32):
        super().__init__()
        self.x = torch.randn(n, 8, generator=torch.Generator().manual_seed(0))

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.process_sample({"x": self.x[i], "index": i})


class Record(pl.Callback):
    """Keep the losses and the order of the samples."""

    def __init__(self):
        self.losses, self.order, self.steps = [], [], []

    def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
        self.losses.append(outputs["loss"].detach().clone())
        self.order += batch["index"].tolist()
        self.steps += batch["global_step"].tolist()


def fit(tmp_path, monkeypatch, enabled, **loader):
    monkeypatch.setenv("SPT_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(spt.get_config(), "_cache_dir", str(tmp_path))
    monkeypatch.setattr(spt.get_config(), "_auto_speedup", enabled)
    monkeypatch.setattr(auto_loader, "_cpus_per_process", lambda devices: 4)
    pl.seed_everything(0)

    def forward(self, batch, stage):
        return {"loss": self.net(batch["x"]).square().mean()}

    net = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 1))
    optim = {"optimizer": {"type": "SGD", "lr": 0.1}}
    module = spt.Module(forward=forward, net=net, optim=optim)
    record = Record()
    trainer = pl.Trainer(
        max_epochs=3,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        callbacks=[record],
    )
    train = DataLoader(Samples(), batch_size=4, shuffle=True, **loader)
    val = DataLoader(Samples(), batch_size=4)
    data = spt.data.DataModule(train=train, val=val)
    spt.Manager(trainer=trainer, module=module, data=data, seed=0)()
    return record, trainer


def test_same_training_with_and_without_speedups(tmp_path, monkeypatch):
    plain, _ = fit(tmp_path / "plain", monkeypatch, enabled=False)
    fast, trainer = fit(tmp_path / "fast", monkeypatch, enabled=True)
    assert trainer.train_dataloader.num_workers > 0
    assert len(plain.losses) == len(fast.losses) == 24
    # Persistent workers draw fewer random numbers between epochs, so later epochs are
    # shuffled differently, as always in PyTorch. The first one is identical.
    assert fast.order[:32] == plain.order[:32]
    torch.testing.assert_close(fast.losses[:8], plain.losses[:8], rtol=0, atol=0)
    for epoch in range(3):
        assert sorted(fast.order[32 * epoch : 32 * (epoch + 1)]) == list(range(32))
    # Workers load ahead, so they see a slightly older step, but it advances.
    assert max(fast.steps) > 0


def test_num_workers_zero_is_respected(tmp_path, monkeypatch):
    _, trainer = fit(tmp_path, monkeypatch, enabled=True, num_workers=0)
    assert trainer.train_dataloader.num_workers == 0


@pytest.mark.parametrize("when", ["at creation", "at the first call"])
def test_augmentation_runs_uncompiled_if_compiling_fails(monkeypatch, when):
    def broken_compile(fn, **kwargs):
        if when == "at creation":
            raise RuntimeError("no compiler here")

        def compiled(*args, **kwargs):
            raise RuntimeError("no compiler here")

        return compiled

    ops = [
        gt.GPURandomResizedCrop(16),
        gt.GPUColorJitter(0.4, 0.4, 0.2, 0.1),
        gt.GPUGaussianBlur(3, p=1.0),
        gt.GPUNormalize([0.5] * 3, [0.5] * 3),
    ]
    x = torch.rand(4, 3, 32, 32)
    torch.manual_seed(0)
    expected = gt.GPUCompose(ops, compile=False)({"image": x})["image"]
    monkeypatch.setattr(safe_compile.torch, "compile", broken_compile)
    messages = []
    sink = logger.add(messages.append, level="WARNING", format="{message}")
    for op in ops:
        op._enable_compile()
    torch.manual_seed(0)
    out = gt.GPUCompose(ops, compile=False)({"image": x})["image"]
    logger.remove(sink)
    torch.testing.assert_close(out, expected)
    assert len(messages) == 4
    assert all("runs uncompiled" in m and "no compiler here" in m for m in messages)
