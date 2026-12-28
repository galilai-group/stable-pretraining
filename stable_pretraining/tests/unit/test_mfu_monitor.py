"""MFUMonitor counts the right FLOPs and logs consistent throughput numbers."""

import sys
import types

import lightning as pl
import pytest
import torch
from loguru import logger
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset

import stable_pretraining as spt
from stable_pretraining.callbacks import mfu_monitor
from stable_pretraining.callbacks.mfu_monitor import MFUMonitor, peak_flops
from stable_pretraining.utils import gpu_info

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
    assert not monitor._counting
    assert torch.utils._python_dispatch._get_current_dispatch_mode() is None


def test_peak_lookup():
    # Every variant is tested in test_gpu_info.py.
    assert peak_flops("NVIDIA H100 PCIe") == 756e12
    assert peak_flops("Some future GPU") is None


class _ProbedModel(_Model):
    """A model with an online probe, stored where the callbacks store theirs."""

    def __init__(self):
        super().__init__()
        self.callbacks_modules = torch.nn.ModuleDict({"probe": torch.nn.Linear(1, 5)})

    def training_step(self, batch, batch_idx):
        out = self.net(batch["image"])
        probe = self.callbacks_modules["probe"](out.detach())
        return out.square().mean() + probe.square().mean()


def test_probes_are_left_out_of_the_mfu_and_logged_next_to_it():
    monitor = MFUMonitor(log_every_n_steps=2, warmup_steps=1, peak_flops=1e9)
    metrics = _fit(monitor, _ProbedModel())[0]
    probe = 2 * 2 * BATCH * 1 * 5  # forward and weight gradient
    assert monitor.flops_per_step == FLOPS
    ratio = metrics["perf/mfu_with_probes_pct"] / metrics["perf/mfu_pct"]
    assert ratio == pytest.approx((FLOPS + probe) / FLOPS, rel=1e-4)
    assert metrics["perf/hfu_pct"] == pytest.approx(
        metrics["perf/mfu_with_probes_pct"], rel=1e-4
    )


def test_no_probe_metric_without_a_probe():
    metrics = _fit(MFUMonitor(log_every_n_steps=2, warmup_steps=1, peak_flops=1e9))[0]
    assert "perf/mfu_with_probes_pct" not in metrics


def test_recomputed_work_counts_in_hfu_but_not_in_mfu():
    class Checkpointed(_Model):
        def training_step(self, batch, batch_idx):
            out = checkpoint(self.net, batch["image"], use_reentrant=False)
            return out.square().mean()

    monitor = MFUMonitor(log_every_n_steps=2, warmup_steps=1, peak_flops=1e9)
    metrics = _fit(monitor, Checkpointed())[0]
    assert monitor.flops_per_step == FLOPS
    assert metrics["perf/hfu_pct"] > 1.1 * metrics["perf/mfu_pct"]


class _FakeMeter:
    """Report fixed values, and note what the monitor asks for."""

    def __init__(self, tfu=0.4, clock=1.0):
        self.values, self.calls = (tfu, clock), []

    def __getattr__(self, name):
        def call():
            self.calls.append(name)
            return self.values if name == "read" else None

        return call


class _WithMeter(MFUMonitor):
    """A monitor whose device has activity counters."""

    def __init__(self, meter, **kwargs):
        super().__init__(log_every_n_steps=2, warmup_steps=0, **kwargs)
        self.fake = meter

    def setup(self, *args, **kwargs):
        super().setup(*args, **kwargs)
        self._meter = self.fake


@pytest.fixture
def log():
    """Collect the text written to the log."""
    lines = []
    sink = logger.add(lambda message: lines.append(str(message)), format="{message}")
    yield lines
    logger.remove(sink)


def test_measurement_of_the_gpu_is_logged(log):
    metrics = _fit(_WithMeter(_FakeMeter(tfu=0.4), peak_flops=1e9))[0]
    assert metrics["perf/tfu_pct"] == pytest.approx(40.0)
    assert any("40.0% TFU (measured by the GPU)" in line for line in log)


def test_meter_is_paused_during_validation():
    meter = _FakeMeter()
    _fit(_WithMeter(meter, peak_flops=1e9), val=True)
    order = [c for c in meter.calls if c in ("pause", "resume")]
    training = order[order.index("resume") :]  # after the sanity check
    assert training[:4] == ["resume", "pause", "resume", "pause"]
    assert order[-1] == "pause", "the last counter snapshot was not released"


@pytest.mark.parametrize(
    "metrics,clock,expected",
    [
        (dict(tfu_pct=40.0, hfu_pct=36.0), 1.0, None),
        (dict(tfu_pct=40.0, hfu_pct=10.0), 1.0, "4.0x the matrix work"),
        (dict(tfu_pct=20.0, hfu_pct=40.0), 1.0, "MFU is too high"),
        (dict(tfu_pct=40.0, hfu_pct=36.0), 0.8, "power or temperature limit"),
        (dict(gpu_starved_pct=80.0), 1.0, "waits for data"),
        (dict(comm_wait_pct=30.0), 1.0, "gradients from other GPUs"),
    ],
)
def test_advice(log, metrics, clock, expected):
    monitor = MFUMonitor(peak_flops=1e9)
    monitor._last_metrics, monitor._clock = metrics, clock
    monitor._total_waited, monitor._total_elapsed = 0.9, 1.0
    monitor._counter = types.SimpleNamespace(share=lambda precision: 0.0)
    monitor._advise()
    if expected is None:
        assert not log
    else:
        assert len(log) == 1
        assert expected in " ".join(log[0].split())


def test_full_fp32_training_gets_a_hint(log):
    _fit(MFUMonitor(log_every_n_steps=2, warmup_steps=0, peak_flops=1e9))
    assert any('precision="bf16-mixed"' in line for line in log)


def test_transformer_engine_is_not_silently_ignored(log, monkeypatch):
    module = types.ModuleType("transformer_engine")
    monkeypatch.setitem(sys.modules, "transformer_engine", module)
    _fit(MFUMonitor(log_every_n_steps=2, warmup_steps=0, peak_flops=1e9))
    assert any("Transformer Engine's kernels cannot be counted" in x for x in log)


@pytest.mark.parametrize(
    "logged,expected",
    [
        (dict(backward_comm_time=9e6, backward_compute_comm_overlap_time=4e6), 0.005),
        (dict(backward_comm_time=4e6, backward_compute_comm_overlap_time=5e6), 0),
        ({}, None),  # another version of PyTorch
    ],
)
def test_time_spent_waiting_for_other_gpus(logged, expected):
    monitor = MFUMonitor()
    monitor._ddp = types.SimpleNamespace(_get_ddp_logging_data=lambda: logged)
    assert monitor._communication_wait() == expected
    monitor._ddp = None
    assert monitor._communication_wait() is None


class _Links:
    """NVML view of a GPU in a bad slot, with a lowered power limit."""

    def pcie(self):
        return 5, 8, 16

    def power_limits(self):
        return 500.0, 700.0

    def nvlinks(self):
        return 0


@pytest.mark.parametrize("ports", [[], [("InfiniBand", "400 Gb/sec")] * 8])
def test_hardware_that_limits_the_speed_is_named(log, monkeypatch, ports):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "NVIDIA H200")
    peak = gpu_info.published_peak("NVIDIA H200")
    monkeypatch.setattr(mfu_monitor, "device_peak", lambda device: (peak, "published"))
    monkeypatch.setattr(mfu_monitor.Nvml, "open", lambda device: _Links())
    monkeypatch.setattr(mfu_monitor, "network_ports", lambda: ports)
    monitor = MFUMonitor()
    trainer = types.SimpleNamespace(num_nodes=2)
    monitor._describe_gpu(trainer, torch.device("cuda"))
    text = " ".join(" ".join(log).split())
    assert monitor._peak == 989.4e12
    assert "PCIe runs on 8 of 16 lanes" in text
    assert "power is limited to 500 W instead of 700 W" in text
    assert ("8 x InfiniBand 400 Gb/sec" in text) == bool(ports)
    assert ("no InfiniBand or RoCE port found" in text) != bool(ports)


@pytest.mark.parametrize(
    "kwargs", [{"log_every_n_steps": 0}, {"warmup_steps": -1}, {"peak_flops": 0}]
)
def test_invalid_arguments(kwargs):
    with pytest.raises(ValueError, match="MFUMonitor"):
        MFUMonitor(**kwargs)


def test_exported():
    assert spt.callbacks.MFUMonitor is MFUMonitor
