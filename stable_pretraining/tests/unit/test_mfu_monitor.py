"""MFUMonitor counts the right FLOPs and logs consistent throughput numbers."""

import types

import lightning as pl
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

import stable_pretraining as spt
from stable_pretraining.callbacks import mfu_monitor
from stable_pretraining.callbacks.mfu_monitor import MFUMonitor, peak_flops

pytestmark = pytest.mark.unit

BATCH, DIM, WIDTH = 4, 8, 16
# Two linear layers. Backward: both weight gradients, and the input gradient of
# the second layer only (the data needs none).
FLOPS = 2 * BATCH * (DIM * WIDTH + WIDTH * 1) * 2 + 2 * BATCH * WIDTH * 1


class _Data(Dataset):
    def __len__(self):
        return 4 * BATCH

    def __getitem__(self, idx):
        return {"image": torch.ones(DIM) * idx}


class _Model(pl.LightningModule):
    def __init__(self, fail_at=None):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(DIM, WIDTH), torch.nn.ReLU(), torch.nn.Linear(WIDTH, 1)
        )
        self.fail_at = fail_at

    def training_step(self, batch, batch_idx):
        if self.global_step == self.fail_at:
            raise RuntimeError("boom")
        return self.net(batch["image"]).square().mean()

    def validation_step(self, batch, batch_idx):
        self.net(batch["image"])

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=1e-4)


class _Record(pl.Callback):
    """Keep every new measurement."""

    def __init__(self):
        self.seen = []

    def on_train_batch_end(self, trainer, *args):
        metrics = {k: float(v) for k, v in trainer.callback_metrics.items()}
        if metrics and (not self.seen or metrics != self.seen[-1]):
            self.seen.append(metrics)


def _fit(monitor, model=None, epochs=3, val=False):
    record = _Record()
    trainer = pl.Trainer(
        max_epochs=epochs,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[monitor, record],
    )
    loader = DataLoader(_Data(), batch_size=BATCH)
    trainer.fit(model or _Model(), loader, loader if val else None)
    return record.seen


@pytest.mark.parametrize("compiled", [False, True])
def test_flops_and_logged_values_are_consistent(compiled):
    model = _Model()
    if compiled:
        # The counter must see through a compiled module.
        model.net.compile(backend="eager")
    monitor = MFUMonitor(log_every_n_steps=2, warmup_steps=1, peak_flops=1e9)
    seen = _fit(monitor, model)
    assert monitor.flops_per_step == FLOPS
    # 12 batches: 1 warmup, 1 counted, then 5 measurements across 3 epochs.
    assert len(seen) == 5
    for metrics in seen:
        step = metrics["perf/step_ms"] / 1e3
        assert metrics["perf/tflops"] == pytest.approx(FLOPS / step / 1e12, rel=1e-4)
        assert metrics["perf/mfu_pct"] == pytest.approx(
            100 * FLOPS / step / 1e9, rel=1e-4
        )
        assert metrics["perf/samples_per_sec"] == pytest.approx(BATCH / step, rel=1e-4)
        assert 0 <= metrics["perf/data_wait_pct"] <= 100


def test_unknown_device_logs_everything_but_mfu():
    seen = _fit(MFUMonitor(log_every_n_steps=2, warmup_steps=0, prefix="p/"))
    assert seen
    assert set(seen[0]) == {
        "p/step_ms",
        "p/tflops",
        "p/samples_per_sec",
        "p/data_wait_pct",
    }


def test_validation_time_is_not_counted(monkeypatch):
    clock = types.SimpleNamespace(now=0.0)

    def tick():
        clock.now += 0.001
        return clock.now

    monkeypatch.setattr(mfu_monitor.time, "perf_counter", tick)

    class SlowValidation(_Model):
        def validation_step(self, batch, batch_idx):
            clock.now += 1000.0

    monitor = MFUMonitor(log_every_n_steps=2, warmup_steps=0, peak_flops=1e9)
    seen = _fit(monitor, SlowValidation(), val=True)
    assert seen and max(m["perf/step_ms"] for m in seen) < 1000


def test_exception_while_counting_restores_torch_state():
    monitor = MFUMonitor(warmup_steps=1)
    with pytest.raises(RuntimeError, match="boom"):
        _fit(monitor, _Model(fail_at=1))
    assert monitor._counting is None
    assert torch.utils._python_dispatch._get_current_dispatch_mode() is None


@pytest.mark.parametrize(
    "name,tflops",
    [
        ("NVIDIA H200", 989.4),
        ("NVIDIA H100 80GB HBM3", 989.4),
        ("NVIDIA H100 PCIe", 756.0),
        ("NVIDIA H100 NVL", 835.0),
        ("NVIDIA A100-SXM4-80GB", 312.0),
        ("NVIDIA A10G", None),
        ("Some future GPU", None),
    ],
)
def test_peak_lookup(name, tflops):
    assert peak_flops(name) == (None if tflops is None else tflops * 1e12)


@pytest.mark.parametrize(
    "kwargs", [{"log_every_n_steps": 0}, {"warmup_steps": -1}, {"peak_flops": 0}]
)
def test_invalid_arguments(kwargs):
    with pytest.raises(ValueError, match="MFUMonitor"):
        MFUMonitor(**kwargs)


def test_exported():
    assert spt.callbacks.MFUMonitor is MFUMonitor
