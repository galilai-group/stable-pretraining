"""Peaks of GPU variants, the GPU's own counters, and network ports."""

import types

import pytest
import torch

from stable_pretraining.utils import gpu_info
from stable_pretraining.utils.gpu_info import (
    Nvml,
    TensorCoreMeter,
    device_peak,
    network_ports,
    published_peak,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "name,tflops",
    [
        ("NVIDIA GB300", 2500.0),
        ("NVIDIA GB200", 2500.0),
        ("NVIDIA B200", 2250.0),
        ("NVIDIA GH200 480GB", 989.4),
        ("NVIDIA H200", 989.4),
        ("NVIDIA H200 NVL", 835.0),
        ("NVIDIA H100 80GB HBM3", 989.4),
        ("NVIDIA H100 PCIe", 756.0),
        ("NVIDIA H100 NVL", 835.0),
        ("NVIDIA H800", 989.4),
        ("NVIDIA H800 PCIe", 756.0),
        ("NVIDIA H20", 148.0),
        ("NVIDIA A100-SXM4-80GB", 312.0),
        ("NVIDIA A100-PCIE-40GB", 312.0),
        ("NVIDIA A800-SXM4-80GB", 312.0),
        ("NVIDIA A40", 149.7),
        ("NVIDIA A10", 125.0),
        ("NVIDIA L40S", 362.0),
        ("NVIDIA L40", 181.0),
        ("NVIDIA L4", 121.0),
        ("Tesla V100-SXM2-32GB", 125.0),
        ("Tesla V100-PCIE-16GB", 112.0),
        ("Tesla V100S-PCIE-32GB", 130.0),
        ("Tesla T4", 65.0),
        ("AMD Instinct MI300X", 1307.0),
        ("AMD Instinct MI355X", 2500.0),
        ("NVIDIA GeForce RTX 4090", None),
        ("NVIDIA A10G", None),
        ("Some future GPU", None),
    ],
)
def test_published_peak_of_each_variant(name, tflops):
    peak = published_peak(name)
    assert (peak and peak.tflops) == tflops


@pytest.mark.parametrize(
    "name,capability",
    [
        ("NVIDIA H100 PCIe", (9, 0)),
        ("NVIDIA H200", (9, 0)),
        ("NVIDIA H200 NVL", (9, 0)),
        ("NVIDIA A100-SXM4-80GB", (8, 0)),
        ("NVIDIA A40", (8, 6)),
        ("NVIDIA A30", (8, 0)),
        ("NVIDIA L40S", (8, 9)),
        ("Tesla V100-SXM2-32GB", (7, 0)),
        ("Tesla T4", (7, 5)),
    ],
)
def test_table_agrees_with_the_architecture(name, capability):
    """SMs x operations per clock x clock gives the published number."""
    peak = published_peak(name)
    computed = peak.sms * gpu_info._FLOP_PER_CLOCK[capability] * peak.clock * 1e-6
    assert computed == pytest.approx(peak.tflops, rel=0.03)


class _FakeNvml:
    def __init__(self, clock=2000.0, active=0.5):
        self.now, self.active, self.freed, self.samples = clock, active, 0, 0

    def max_clock(self):
        return self.now

    clock = max_clock

    def tensor_sample(self):
        self.samples += 1
        return self.samples

    def tensor_active(self, start, end):
        return self.active

    def free(self, *samples):
        self.freed += len(samples)


def _device(monkeypatch, name, sms, capability=(9, 0)):
    props = types.SimpleNamespace(
        name=name, multi_processor_count=sms, major=capability[0], minor=capability[1]
    )
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: props)
    monkeypatch.setattr(Nvml, "open", classmethod(lambda cls, device: _FakeNvml()))
    return device_peak(torch.device("cuda"))


def test_full_chip_has_the_published_peak(monkeypatch):
    peak, source = _device(monkeypatch, "NVIDIA H200", 132)
    assert (peak.tflops, peak.clock, source) == (989.4, 1830, "published")


def test_mig_slice_gets_its_share_of_the_peak(monkeypatch):
    peak, source = _device(monkeypatch, "NVIDIA H100 80GB HBM3 MIG 1g.10gb", 16)
    assert peak.tflops == pytest.approx(989.4 * 16 / 132)
    assert "16 of 132" in source


def test_mig_slice_of_unknown_size_has_no_peak(monkeypatch):
    assert _device(monkeypatch, "NVIDIA B200 MIG 1g.23gb", 18) == (None, "unknown")


def test_gpu_that_is_not_in_the_table_is_estimated(monkeypatch):
    peak, source = _device(monkeypatch, "NVIDIA GeForce RTX 4090", 128, (8, 9))
    assert peak.tflops == pytest.approx(128 * 1024 * 2000 * 1e-6)
    assert source == "estimated"


def test_unknown_architecture_has_no_peak(monkeypatch):
    assert _device(monkeypatch, "Some GPU", 128, (99, 0)) == (None, "unknown")


@pytest.fixture
def clock(monkeypatch):
    """A clock that only moves when the test says so."""
    clock = types.SimpleNamespace(now=0.0)
    monkeypatch.setattr(gpu_info.time, "perf_counter", lambda: clock.now)
    return clock


def test_meter_is_activity_times_clock(clock):
    nvml = _FakeNvml(clock=915.0, active=0.5)
    meter = TensorCoreMeter(nvml, reference_clock=1830.0)
    meter.resume()
    meter.sample_clock()
    clock.now = 1.0
    assert meter.read() == (pytest.approx(0.25), pytest.approx(0.5))


def test_meter_waits_until_the_counters_are_refreshed(clock):
    """The counters of the GPU read 0 over less than 100 ms."""
    nvml = _FakeNvml(clock=1830.0, active=0.5)
    meter = TensorCoreMeter(nvml, reference_clock=1830.0)
    meter.resume()
    meter.sample_clock()
    clock.now = 0.05
    assert meter.read() is None
    clock.now = 0.25  # the first 50 ms are not lost
    assert meter.read()[0] == pytest.approx(0.5)
    assert nvml.samples == 3


def test_meter_does_not_credit_a_clock_above_the_reference(clock):
    nvml = _FakeNvml(clock=1980.0, active=0.5)
    meter = TensorCoreMeter(nvml, reference_clock=1830.0)
    meter.resume()
    meter.sample_clock()
    clock.now = 1.0
    assert meter.read()[0] == pytest.approx(0.5)


def test_meter_leaves_pauses_out_and_weighs_by_time(clock):
    nvml = _FakeNvml(clock=1830.0, active=0.8)
    meter = TensorCoreMeter(nvml, reference_clock=1830.0)
    meter.sample_clock()
    meter.resume()
    clock.now = 3.0
    meter.pause()
    clock.now = 1000.0  # validation
    meter.resume()
    nvml.active = 0.4
    clock.now = 1001.0
    assert meter.read()[0] == pytest.approx((3 * 0.8 + 1 * 0.4) / 4)
    meter.pause()
    assert nvml.freed == nvml.samples, "a counter snapshot was leaked"


@pytest.mark.parametrize("broken", ["tensor_sample", "tensor_active"])
def test_gpu_without_counters_gives_no_measurement(clock, broken):
    nvml = _FakeNvml()
    setattr(nvml, broken, lambda *args: None)
    meter = TensorCoreMeter(nvml, reference_clock=1830.0)
    meter.resume()
    meter.sample_clock()
    for clock.now in (1.0, 2.0):
        assert meter.read() is None


def test_nvml_errors_never_reach_training():
    class Broken:
        def __getattr__(self, name):
            raise RuntimeError("driver is gone")

    nvml = Nvml(Broken(), handle=None)
    for query in ("max_clock", "clock", "power_limits", "pcie", "tensor_sample"):
        assert getattr(nvml, query)() is None
    assert nvml.tensor_active(1, 2) is None
    assert nvml.nvlinks() == 0


def test_no_nvml_without_a_gpu(monkeypatch):
    def no_gpu(device):
        raise RuntimeError("No CUDA GPUs are available")

    monkeypatch.setattr(torch.cuda, "get_device_properties", no_gpu)
    assert Nvml.open(torch.device("cuda")) is None


def test_network_ports_lists_active_ports(tmp_path):
    for name, state, layer, rate in (
        ("mlx5_0", "4: ACTIVE", "InfiniBand", "400 Gb/sec (4X NDR)"),
        ("mlx5_1", "4: ACTIVE", "InfiniBand", "400 Gb/sec (4X NDR)"),
        ("mlx5_2", "1: DOWN", "Ethernet", "200 Gb/sec (2X NDR)"),
    ):
        port = tmp_path / name / "ports" / "1"
        port.mkdir(parents=True)
        for file, text in (("state", state), ("link_layer", layer), ("rate", rate)):
            (port / file).write_text(text + "\n")
    (tmp_path / "broken" / "ports" / "1").mkdir(parents=True)
    assert network_ports(str(tmp_path)) == [("InfiniBand", "400 Gb/sec")] * 2
    assert network_ports(str(tmp_path / "missing")) == []


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_real_gpu_measures_matrix_products():
    device = torch.device("cuda", 0)
    peak, _ = device_peak(device)
    nvml = Nvml.open(device)
    if nvml is None or peak is None or nvml.tensor_sample() is None:
        pytest.skip("this GPU has no activity counters")
    meter = TensorCoreMeter(nvml, peak.clock)
    x = torch.randn(4096, 4096, device=device, dtype=torch.bfloat16)
    meter.resume()
    for _ in range(3000):
        y = x @ x
    torch.cuda.synchronize()
    meter.sample_clock()
    tfu, clock = meter.read()
    assert y.isfinite().any()
    assert 0.2 < tfu <= 1.0
    assert clock > 0.3
