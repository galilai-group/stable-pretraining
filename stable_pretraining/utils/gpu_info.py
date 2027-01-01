"""What the GPU can do at best, what it is doing, and how it is connected."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import NamedTuple, Optional

import torch


class Peak(NamedTuple):
    """Published dense (no sparsity) FP16/BF16 peak of one device."""

    tflops: float
    # Number of streaming multiprocessors (SMs) and clock (MHz) behind that number.
    # ``None``: not published.
    sms: Optional[int] = None
    clock: Optional[float] = None


# Matched against ``torch.cuda.get_device_name()``. The first match wins, so variants
# with their own number come before the family. Sources: NVIDIA and AMD data sheets
# (halved when they are given with sparsity), and for Blackwell clocks
# https://developer.nvidia.com/blog/measure-gpu-compute-efficiency-at-scale-with-nvidia-tensor-flop-utilization/
_PEAKS = (
    (r"\bGB300\b", Peak(2500.0, None, 2070)),
    (r"\bGB200\b", Peak(2500.0, None, 2062)),
    (r"\bB[23]00\b", Peak(2250.0, None, 1965)),
    (r"\bB100\b", Peak(1750.0)),
    (r"\bGH200\b", Peak(989.4, 132, 1830)),
    (r"\bH[12]00 NVL\b", Peak(835.0, 132, 1545)),
    (r"\bH[18]00 PCIe\b", Peak(756.0, 114, 1620)),
    (r"\bH[128]00\b", Peak(989.4, 132, 1830)),
    (r"\bH20\b", Peak(148.0)),
    (r"\bA[18]00\b", Peak(312.0, 108, 1410)),
    (r"\bA40\b", Peak(149.7, 84, 1740)),
    (r"\bA30\b", Peak(165.0, 56, 1440)),
    (r"\bA10\b", Peak(125.0, 72, 1695)),
    (r"\bRTX A6000\b", Peak(154.8, 84, 1800)),
    (r"\bL40S\b", Peak(362.0, 142, 2520)),
    (r"\bL40\b", Peak(181.0)),
    (r"\bL4\b", Peak(121.0)),
    (r"\bV100S", Peak(130.0, 80, 1597)),
    (r"\bV100-SXM", Peak(125.0, 80, 1530)),
    (r"\bV100-(PCIE|FHHL)\b", Peak(112.0, 80, 1380)),
    (r"\bT4\b", Peak(65.0, 40, 1590)),
    (r"\bMI355X\b", Peak(2500.0)),
    (r"\bMI350X\b", Peak(2300.0)),
    (r"\bMI3[02][05]X\b", Peak(1307.0)),
    (r"\bMI250X\b", Peak(191.5)),  # per device: half of a card
)

# FP16 operations per clock and SM, by CUDA compute capability.
_FLOP_PER_CLOCK = {
    (7, 0): 1024,
    (7, 5): 1024,
    (8, 0): 2048,
    (8, 6): 1024,
    (8, 9): 1024,
    (9, 0): 4096,
    (12, 0): 1024,
}


def published_peak(device_name: str) -> Optional[Peak]:
    """Look up the FP16/BF16 peak of a GPU by name, or return ``None`` if unknown."""
    for pattern, peak in _PEAKS:
        if re.search(pattern, device_name):
            return peak
    return None


def device_peak(device: torch.device) -> tuple[Optional[Peak], str]:
    """Return the FP16/BF16 peak of this very device, and how it was found.

    The published number holds for the full chip. A device with fewer active SMs (a MIG
    slice, or a cut-down variant that has the same name) gets its share. A GPU that is
    not in the table gets an estimate from its architecture, SMs and highest clock.
    """
    props = torch.cuda.get_device_properties(device)
    peak = published_peak(props.name)
    sms = getattr(props, "multi_processor_count", None)
    if peak is not None:
        if peak.sms and sms and sms < peak.sms:
            scaled = Peak(peak.tflops * sms / peak.sms, sms, peak.clock)
            return scaled, f"published, for {sms} of {peak.sms} SMs"
        if "MIG" in props.name:  # an unknown share of the chip
            return None, "unknown"
        return peak, "published"
    per_clock = _FLOP_PER_CLOCK.get((props.major, props.minor))
    nvml = Nvml.open(device)
    clock = nvml.max_clock() if nvml else None
    if per_clock and clock and sms:
        return Peak(sms * per_clock * clock * 1e-6, sms, clock), "estimated"
    return None, "unknown"


class Nvml:
    """The few NVML queries needed here. Every one returns ``None`` if it fails."""

    def __init__(self, lib, handle):
        self._lib, self._handle = lib, handle

    @classmethod
    def open(cls, device: torch.device) -> Optional[Nvml]:
        """Return the NVML view of a CUDA device, or ``None`` if there is none."""
        try:
            import pynvml

            uuid = str(torch.cuda.get_device_properties(device).uuid)
            if not uuid.startswith(("GPU-", "MIG-")):
                uuid = f"GPU-{uuid}"
            pynvml.nvmlInit()
            return cls(pynvml, pynvml.nvmlDeviceGetHandleByUUID(uuid.encode()))
        except Exception:
            return None

    def _get(self, name, *args):
        try:
            return getattr(self._lib, name)(self._handle, *args)
        except Exception:
            return None

    def max_clock(self) -> Optional[float]:
        """Highest SM clock in MHz."""
        return self._get("nvmlDeviceGetMaxClockInfo", 1)

    def clock(self) -> Optional[float]:
        """Current SM clock in MHz."""
        return self._get("nvmlDeviceGetClockInfo", 1)

    def power_limits(self) -> Optional[tuple[float, float]]:
        """Current and default power limits in W."""
        now = self._get("nvmlDeviceGetPowerManagementLimit")
        default = self._get("nvmlDeviceGetPowerManagementDefaultLimit")
        return (now / 1e3, default / 1e3) if now and default else None

    def pcie(self) -> Optional[tuple[int, int, int]]:
        """Highest PCIe generation of this link, its lanes in use, and its lanes."""
        # The generation in use is not given: it goes down when the GPU is idle.
        values = (
            self._get("nvmlDeviceGetMaxPcieLinkGeneration"),
            self._get("nvmlDeviceGetCurrPcieLinkWidth"),
            self._get("nvmlDeviceGetMaxPcieLinkWidth"),
        )
        return values if all(values) else None

    def nvlinks(self) -> int:
        """Number of active NVLinks."""
        return sum(self._get("nvmlDeviceGetNvLinkState", i) == 1 for i in range(18))

    def tensor_sample(self):
        """Snapshot of the GPU's activity counters (Hopper and later)."""
        try:
            sample = self._lib.nvmlGpmSampleAlloc()
            self._lib.nvmlGpmSampleGet(self._handle, sample)
            return sample
        except Exception:
            return None

    def tensor_active(self, start, end) -> Optional[float]:
        """Share of the time, from 0 to 1, that the tensor cores were busy."""
        lib = self._lib
        try:
            query = lib.c_nvmlGpmMetricsGet_t()
            query.version = lib.NVML_GPM_METRICS_GET_VERSION
            query.numMetrics = 1
            query.sample1, query.sample2 = start, end
            query.metrics[0].metricId = lib.NVML_GPM_METRIC_ANY_TENSOR_UTIL
            lib.nvmlGpmMetricsGet(query)
            value = query.metrics[0].value / 100
            valid = query.metrics[0].nvmlReturn == 0 and 0 <= value <= 1
            return value if valid else None
        except Exception:
            return None

    def free(self, *samples) -> None:
        """Release snapshots."""
        for sample in samples:
            if sample is not None:
                self._lib.nvmlGpmSampleFree(sample)


# The GPU refreshes its activity counters every 100 ms. Over a shorter time they read 0.
_SHORTEST_MEASUREMENT = 0.2


class TensorCoreMeter:
    """Measure how much of their peak the tensor cores reach, from GPU counters.

    This is NVIDIA's Tensor FLOP Utilization (TFU): the share of time that the tensor
    cores are busy, times the clock over the clock of the published peak. It needs no
    FLOPs formula, so it checks one: it is precise for every kernel and number format.
    It includes work that MFU leaves out, such as recomputation and padding.

    Reading the counters takes a fraction of a millisecond and does not wait for the GPU.

    Args:
        nvml: NVML view of the device.
        reference_clock: Clock (MHz) of the published peak.
    """

    def __init__(self, nvml: Nvml, reference_clock: float):
        self._nvml = nvml
        self._reference = reference_clock
        self._start = None
        self._clear()

    def _clear(self):
        self._busy = self._time = 0.0
        self._clocks: list = []

    def resume(self) -> None:
        """Start, or continue after :meth:`pause`."""
        if self._start is None:
            self._start = self._nvml.tensor_sample()
            self._began = time.perf_counter()

    def pause(self) -> None:
        """Leave out the time until :meth:`resume`."""
        if self._start is None:
            return
        end, elapsed = self._nvml.tensor_sample(), time.perf_counter() - self._began
        active = None
        if end is not None and elapsed >= _SHORTEST_MEASUREMENT:
            active = self._nvml.tensor_active(self._start, end)
        if active is not None:
            self._busy += active * elapsed
            self._time += elapsed
        self._nvml.free(self._start, end)
        self._start = None

    def sample_clock(self) -> None:
        """Note the current clock. Call this a few times per measurement."""
        clock = self._nvml.clock()
        if clock:
            self._clocks.append(clock)

    def read(self) -> Optional[tuple[float, float]]:
        """Return TFU and the clock over its reference, then start again.

        ``None`` if the GPU has no such counters, or if it is too early: then the
        measurement goes on until the next call.
        """
        if self._start is not None and not self._time:
            if time.perf_counter() - self._began < _SHORTEST_MEASUREMENT:
                return None
        self.pause()
        result = None
        if self._time and self._clocks:
            clock = sum(self._clocks) / len(self._clocks) / self._reference
            result = self._busy / self._time * min(clock, 1.0), clock
        self._clear()
        self.resume()
        return result


def network_ports(root: str = "/sys/class/infiniband") -> list[tuple[str, str]]:
    """List the active InfiniBand and RoCE ports: ``(link layer, rate)``."""
    ports = []
    for port in sorted(Path(root).glob("*/ports/*")):
        try:
            if "ACTIVE" in (port / "state").read_text():
                layer = (port / "link_layer").read_text().strip()
                rate = (port / "rate").read_text().strip()
                ports.append((layer, re.sub(r" ?\(.*\)", "", rate)))
        except OSError:
            continue
    return ports
