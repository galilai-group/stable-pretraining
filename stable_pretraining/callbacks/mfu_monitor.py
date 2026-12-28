"""Throughput and model FLOPs utilization (MFU) monitor.

GPU "utilization" as reported by ``nvidia-smi`` (and
:class:`~stable_pretraining.callbacks.HardwareMonitor`) only says that *some*
kernel was running. MFU says how much of the GPU's arithmetic is being used:

    MFU = FLOPs of one training step / (seconds per step x peak FLOP/s)

:class:`MFUMonitor` logs it during training, next to the share of time spent
waiting for the next batch, which tells a slow data pipeline apart from a slow
model.
"""

from __future__ import annotations

import contextlib
import re
import time
from typing import Any, Optional

import torch
from lightning.pytorch import Callback, LightningModule, Trainer
from loguru import logger as logging
from torch.utils.flop_counter import FlopCounterMode

from .utils import log_header

# Dense (no sparsity) FP16/BF16 peak of one device, in TFLOP/s, matched against
# ``torch.cuda.get_device_name()``. The first match wins, so variants with their
# own number come before the family.
_PEAK_TFLOPS = (
    (r"\bB200\b", 2250.0),
    (r"\bGH200\b", 989.4),
    (r"\bH[12]00 NVL\b", 835.0),
    (r"\bH100 PCIe\b", 756.0),
    (r"\bH[12]00\b", 989.4),
    (r"\bA100\b", 312.0),
    (r"\bA30\b", 165.0),
    (r"\bA10\b", 125.0),
    (r"\bL40S\b", 362.0),
    (r"\bL4\b", 121.0),
    (r"\bV100-SXM2\b", 125.0),
    (r"\bT4\b", 65.0),
    (r"\bMI300X\b", 1307.0),
)


def peak_flops(device_name: str) -> Optional[float]:
    """Return the dense FP16/BF16 peak of a GPU in FLOP/s, or ``None`` if unknown.

    Args:
        device_name: Name as returned by ``torch.cuda.get_device_name()``.
    """
    for pattern, tflops in _PEAK_TFLOPS:
        if re.search(pattern, device_name):
            return tflops * 1e12
    return None


def _batch_size(trainer: Trainer, batch: Any) -> Optional[int]:
    """Per-device number of samples in ``batch``: the loader's, else the first tensor's."""
    size = getattr(trainer.train_dataloader, "batch_size", None)
    if isinstance(size, int):
        return size
    for leaf in torch.utils._pytree.tree_leaves(batch):
        if isinstance(leaf, torch.Tensor) and leaf.ndim > 0:
            return leaf.shape[0]
    return None


class MFUMonitor(Callback):
    """Log model FLOPs utilization, throughput and data-loading wait.

    The FLOPs of one training step (forward and backward, probes included) are
    counted once with :class:`torch.utils.flop_counter.FlopCounterMode`. After
    that the callback only reads the clock: it never synchronizes the GPU.

    **Logged values**, averaged over ``log_every_n_steps`` training steps:

    - ``perf/mfu_pct``: FLOPs utilization of one device, in percent.
    - ``perf/tflops``: achieved TFLOP/s of one device.
    - ``perf/samples_per_sec``: dataset samples per second over all devices.
    - ``perf/step_ms``: wall-clock time per training batch.
    - ``perf/data_wait_pct``: share of that time between the end of a batch and
      the start of the next one: loading, transfer, and GPU augmentations.
    - ``perf/gpu_starved_pct``: share of the steps that found the GPU without work
      (CUDA only). When it is low, the GPU is the bottleneck, as it should be. When
      it is high, data loading or Python is.

    The first measurement and the average are also written to the log, with advice
    when the GPU is starved.

    Example::

        trainer = pl.Trainer(callbacks=[spt.callbacks.MFUMonitor()], ...)

    Args:
        log_every_n_steps: Number of training batches in one measurement.
        warmup_steps: Number of batches to skip before counting FLOPs, so that
            compilation and data-worker startup are not measured.
        peak_flops: Peak FLOP/s of one device. ``None`` looks the GPU up in a table
            of dense FP16/BF16 peaks. ``perf/mfu_pct`` is not logged when the GPU
            is not in the table.
        prefix: Prefix of the logged names.

    Note:
        - The FP16/BF16 peak is used whatever the precision of the run. A full
          FP32 run therefore shows the low MFU that it really has.
        - Matrix products, convolutions and attention are counted. Custom kernels
          are not, and neither are element-wise operations. Layers that
          activation checkpointing runs twice are counted twice.
        - FLOPs are counted on one batch. If the work changes from batch to batch
          (e.g. a random number of tokens), the logged values are approximate.
        - Compiled modules run uncompiled for the one batch that is counted.
        - Validation time is not included.
    """

    def __init__(
        self,
        log_every_n_steps: int = 50,
        warmup_steps: int = 10,
        peak_flops: Optional[float] = None,
        prefix: str = "perf/",
    ):
        super().__init__()
        if log_every_n_steps < 1:
            raise ValueError(
                f"MFUMonitor: log_every_n_steps must be >= 1, got {log_every_n_steps}"
            )
        if warmup_steps < 0:
            raise ValueError(
                f"MFUMonitor: warmup_steps must be >= 0, got {warmup_steps}"
            )
        if peak_flops is not None and peak_flops <= 0:
            raise ValueError(f"MFUMonitor: peak_flops must be > 0, got {peak_flops}")
        self.log_every_n_steps = log_every_n_steps
        self.warmup_steps = warmup_steps
        self.peak_flops = peak_flops
        self.prefix = prefix

        self.flops_per_step: Optional[int] = None
        self._seen = 0
        self._counting: Optional[contextlib.ExitStack] = None
        self._counter: Optional[FlopCounterMode] = None
        # End of the previous batch. ``None``: the next batch is not measured.
        self._last_end: Optional[float] = None
        self._reset_window()

    def _reset_window(self) -> None:
        """Start a new measurement."""
        self._elapsed = 0.0
        self._waited = 0.0
        self._starved = 0
        self._steps = 0

    def setup(self, trainer: Trainer, pl_module: LightningModule, stage: str) -> None:
        if stage != "fit":
            return
        self._seen = 0
        self.flops_per_step = None
        self._last_end = None
        self._gpu_done = None
        self._total_elapsed = self._total_waited = 0.0
        self._total_steps = self._total_starved = 0
        self._reset_window()
        device = trainer.strategy.root_device
        if self.peak_flops is None and device.type == "cuda":
            self.peak_flops = peak_flops(torch.cuda.get_device_name(device))
        log_header("MFUMonitor")
        if self.peak_flops is None:
            logging.warning(
                f"! no peak FLOP/s known for {device}: {self.prefix}mfu_pct will not "
                "be logged. Pass MFUMonitor(peak_flops=...) to enable it."
            )
        else:
            logging.info(f"  peak: {self.peak_flops / 1e12:.0f} TFLOP/s per device")

    def on_train_batch_start(
        self, trainer: Trainer, pl_module: LightningModule, batch: Any, batch_idx: int
    ) -> None:
        now = time.perf_counter()
        if self.flops_per_step is None and self._seen >= self.warmup_steps:
            self._start_counting()
        elif self._last_end is not None:
            self._waited += now - self._last_end
            # Asking whether the GPU passed this point does not wait for it.
            if self._gpu_done is not None and self._gpu_done.query():
                self._starved += 1

    def on_train_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        self._seen += 1
        if self._counting is not None:
            self._stop_counting()
            self.flops_per_step = self._counter.get_total_flops()
            self._counter = None
            logging.info(
                f"  MFUMonitor: {self.flops_per_step / 1e12:.3f} TFLOP per step"
            )
        if self.flops_per_step is None:
            return

        now = time.perf_counter()
        last_end, self._last_end = self._last_end, now
        if pl_module.device.type == "cuda":
            self._gpu_done = torch.cuda.Event()
            self._gpu_done.record()
        if last_end is None:
            return
        self._elapsed += now - last_end
        self._steps += 1
        if self._steps < self.log_every_n_steps:
            return

        self._total_elapsed += self._elapsed
        self._total_waited += self._waited
        self._total_steps += self._steps
        self._total_starved += self._starved
        step = self._elapsed / self._steps
        achieved = self.flops_per_step / step
        metrics = {
            "step_ms": 1e3 * step,
            "data_wait_pct": 100.0 * self._waited / self._elapsed,
            "tflops": achieved / 1e12,
        }
        if self._gpu_done is not None:
            metrics["gpu_starved_pct"] = 100.0 * self._starved / self._steps
        size = _batch_size(trainer, batch)
        if size is not None:
            metrics["samples_per_sec"] = size * trainer.world_size / step
        if self.peak_flops is not None:
            metrics["mfu_pct"] = 100.0 * achieved / self.peak_flops
        pl_module.log_dict(
            # CPU tensors: Lightning would copy plain numbers to the GPU and wait.
            {f"{self.prefix}{k}": torch.tensor(v) for k, v in metrics.items()},
            on_step=True,
            on_epoch=False,
            batch_size=1,
        )
        if self._total_steps == self._steps:
            self._log_summary("first measurement")
        self._reset_window()

    def _log_summary(self, when: str) -> None:
        """Say in words how fast training is, and what to do about slow data."""
        step = self._total_elapsed / self._total_steps
        waited = 100.0 * self._total_waited / self._total_elapsed
        text = f"  MFUMonitor, {when}: {1e3 * step:.1f} ms per step"
        if self.peak_flops is not None:
            text += f", {100 * self.flops_per_step / step / self.peak_flops:.1f}% MFU"
        if self._gpu_done is None:
            logging.info(text)
            return
        starved = 100.0 * self._total_starved / self._total_steps
        logging.info(f"{text}, GPU out of work in {starved:.0f}% of the steps")
        if starved > 50 and waited > 50:
            logging.warning(
                "! the GPU waits for data: use more data workers, or move the "
                "augmentations to the GPU with gpu_transform"
            )
        elif starved > 50:
            logging.warning(
                "! the GPU waits for Python: use a larger batch, or fewer callbacks "
                "and logged values"
            )

    def on_fit_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if self._total_steps:
            self._log_summary(f"average of {self._total_steps} steps")

    def on_validation_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self._validation_start = time.perf_counter()

    def on_validation_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if self._last_end is not None:
            self._last_end += time.perf_counter() - self._validation_start

    def on_exception(
        self, trainer: Trainer, pl_module: LightningModule, exception: BaseException
    ) -> None:
        self._stop_counting()

    def _start_counting(self) -> None:
        self._counter = FlopCounterMode(display=False)
        self._counting = contextlib.ExitStack()
        # The counter sees individual operations, not compiled graphs.
        self._counting.enter_context(torch.compiler.set_stance("force_eager"))
        self._counting.enter_context(self._counter)

    def _stop_counting(self) -> None:
        if self._counting is not None:
            self._counting.close()
            self._counting = None
