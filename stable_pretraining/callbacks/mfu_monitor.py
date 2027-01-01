"""Throughput and model FLOPs utilization (MFU) monitor.

GPU "utilization" as reported by ``nvidia-smi`` (and
:class:`~stable_pretraining.callbacks.HardwareMonitor`) only says that *some*
kernel was running. MFU says how much of the GPU's arithmetic is being used:

    MFU = FLOPs of one training step / (seconds per step x peak FLOP/s)

:class:`MFUMonitor` logs it during training, next to what explains it: the share of
time spent waiting for data or for the other GPUs, and how busy the GPU itself says that
its matrix units are.
"""

from __future__ import annotations

import sys
import time
from typing import Any, Optional

import torch
from lightning.pytorch import Callback, LightningModule, Trainer
from loguru import logger as logging

from ..utils.flops import TrainingFlopCounter
from ..utils.gpu_info import (
    Nvml,
    TensorCoreMeter,
    device_peak,
    network_ports,
    published_peak,
)
from .utils import log_header


def peak_flops(device_name: str) -> Optional[float]:
    """Return the dense FP16/BF16 peak of a GPU in FLOP/s, or ``None`` if unknown.

    Args:
        device_name: Name as returned by ``torch.cuda.get_device_name()``.
    """
    peak = published_peak(device_name)
    return peak and peak.tflops * 1e12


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
    """Log model FLOPs utilization, throughput, and what holds them back.

    The FLOPs of one training step (forward and backward) are counted once, with
    :class:`~stable_pretraining.utils.flops.TrainingFlopCounter`. After that the
    callback only reads the clock and a few counters: it never waits for the GPU.

    **Logged values**, averaged over ``log_every_n_steps`` training steps:

    - ``perf/mfu_pct``: model FLOPs utilization of one device, in percent, as defined in
      the PaLM paper: only what the forward and backward passes need. Online probes and
      recomputed work (activation checkpointing, FlashAttention's backward pass)
      are left out.
    - ``perf/mfu_with_probes_pct``: the same with online probes, if there are any.
    - ``perf/hfu_pct``: hardware FLOPs utilization: everything that was counted,
      recomputed work included.
    - ``perf/tfu_pct``: the same, *measured by the GPU*: the share of their peak that its
      tensor cores reach (NVIDIA Hopper and later, needs ``nvidia-ml-py``). It needs
      no FLOPs formula, and includes padding inside kernels, so it is normally above
      ``hfu_pct``.
    - ``perf/tflops``: achieved TFLOP/s of one device, for the model.
    - ``perf/samples_per_sec``: dataset samples per second over all devices.
    - ``perf/step_ms``: wall-clock time per training batch.
    - ``perf/data_wait_pct``: share of that time between the end of a batch and
      the start of the next one: loading, transfer, and GPU augmentations.
    - ``perf/gpu_starved_pct``: share of the steps that found the GPU without work
      (CUDA only). When it is low, the GPU is the bottleneck, as it should be. When
      it is high, data loading or Python is.
    - ``perf/comm_wait_pct``: share of the time that gradients travel between GPUs
      while nothing is computed (``DistributedDataParallel`` only). When it is high, the
      network is the bottleneck.

    The log also says which GPU this is and how it is connected, how the FLOPs split up,
    and what to do when something other than the GPU limits the speed.

    Example::

        trainer = pl.Trainer(callbacks=[spt.callbacks.MFUMonitor()], ...)

    Args:
        log_every_n_steps: Number of training batches in one measurement.
        warmup_steps: Number of batches to skip before counting FLOPs, so that
            compilation and data-worker startup are not measured.
        peak_flops: Peak FP16/BF16 FLOP/s of one device. ``None`` uses the published
            dense peak of the GPU, scaled down for a MIG slice, or an estimate from its
            architecture if it is not in the table. ``perf/mfu_pct`` is not logged when
            neither is known.
        prefix: Prefix of the logged names.

    Note:
        - Every operation is compared with the peak of its own precision if that is
          faster than BF16: FP8 matrix products count against the FP8 peak, twice as
          high. FP32 is compared with the BF16 peak, so a full FP32 run shows the
          low MFU that it really has.
        - Matrix products, convolutions and attention are counted, element-wise
          operations are not. Attention is counted for SDPA, the ``flash-attn`` package
          and FlexAttention, where the blocks that the mask skips do not count. Causal
          attention counts as full attention, as usual. The log names custom kernels
          that are not counted, if they can be recognized.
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

        # FLOPs of the model in one step, without probes and recomputation.
        self.flops_per_step: Optional[int] = None
        self._peak = peak_flops
        self._seen = 0
        self._counter: Optional[TrainingFlopCounter] = None
        self._counting = False
        self._meter: Optional[TensorCoreMeter] = None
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
        self._last_metrics: dict = {}
        self._reset_window()
        log_header("MFUMonitor")
        device = trainer.strategy.root_device
        self._peak, self._meter = self.peak_flops, None
        if device.type == "cuda":
            self._describe_gpu(trainer, device)
        if self._peak is None:
            logging.warning(
                f"! no peak FLOP/s known for {device}: {self.prefix}mfu_pct will not "
                "be logged. Pass MFUMonitor(peak_flops=...) to enable it."
            )
        else:
            logging.info(f"  peak: {self._peak / 1e12:.0f} TFLOP/s per device")

    def _describe_gpu(self, trainer: Trainer, device: torch.device) -> None:
        """Log what this GPU is and how it is connected; set the peak and the meter."""
        name = torch.cuda.get_device_name(device)
        peak, source = device_peak(device)
        if self._peak is None and peak is not None:
            self._peak = peak.tflops * 1e12
            logging.info(f"  GPU: {name} (FP16/BF16 peak: {source})")
        else:
            logging.info(f"  GPU: {name}")

        nvml = Nvml.open(device)
        if nvml is None:
            logging.info("  no NVML: install nvidia-ml-py to read the GPU's counters")
        else:
            if peak is not None and peak.clock and "MIG" not in name:
                self._meter = TensorCoreMeter(nvml, peak.clock)
            power, pcie, links = nvml.power_limits(), nvml.pcie(), nvml.nvlinks()
            if pcie is not None:
                generation, lanes, max_lanes = pcie
                logging.info(
                    f"  links: PCIe {generation}.0 x{lanes}"
                    + (f", {links} NVLinks" if links else "")
                )
                if lanes < max_lanes:
                    logging.warning(
                        f"! PCIe runs on {lanes} of {max_lanes} lanes: batches take "
                        "longer to reach this GPU"
                    )
            if power is not None and power[0] < 0.99 * power[1]:
                logging.warning(
                    f"! power is limited to {power[0]:.0f} W instead of {power[1]:.0f} "
                    "W: the GPU cannot hold its peak clock"
                )
        if trainer.num_nodes > 1:
            ports = network_ports()
            counts = {port: ports.count(port) for port in dict.fromkeys(ports)}
            if counts:
                text = ", ".join(f"{n} x {a} {b}" for (a, b), n in counts.items())
                logging.info(f"  network: {text}")
            else:
                logging.warning(
                    "! no InfiniBand or RoCE port found: gradients travel between nodes "
                    "over plain Ethernet"
                )

    def on_train_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self._ddp = trainer.strategy.model
        if not isinstance(self._ddp, torch.nn.parallel.DistributedDataParallel):
            self._ddp = None

    def on_train_batch_start(
        self, trainer: Trainer, pl_module: LightningModule, batch: Any, batch_idx: int
    ) -> None:
        now = time.perf_counter()
        if self.flops_per_step is None and self._seen >= self.warmup_steps:
            probes = getattr(pl_module, "callbacks_modules", None)
            self._counter = TrainingFlopCounter(probes.values() if probes else ())
            self._counter.__enter__()
            self._counting = True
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
        if self._counting:
            self._stop_counting()
            self.flops_per_step = self._counter.total("model")
            self._describe_flops()
            if self._meter is not None:
                self._meter.resume()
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
        if self._meter is not None:
            if self._steps % max(1, self.log_every_n_steps // 10) == 0:
                self._meter.sample_clock()
        if self._steps < self.log_every_n_steps:
            return

        self._total_elapsed += self._elapsed
        self._total_waited += self._waited
        self._total_steps += self._steps
        self._total_starved += self._starved
        metrics = self._measure(trainer, batch)
        pl_module.log_dict(
            # CPU tensors: Lightning would copy plain numbers to the GPU and wait.
            {f"{self.prefix}{k}": torch.tensor(v) for k, v in metrics.items()},
            on_step=True,
            on_epoch=False,
            batch_size=1,
        )
        self._last_metrics = metrics
        if self._total_steps == self._steps:
            self._log_summary("first measurement")
            self._advise()
        self._reset_window()

    def _measure(self, trainer: Trainer, batch: Any) -> dict:
        """Return the values to log for the steps since the last measurement."""
        step = self._elapsed / self._steps
        metrics = {
            "step_ms": 1e3 * step,
            "data_wait_pct": 100.0 * self._waited / self._elapsed,
            "tflops": self.flops_per_step / step / 1e12,
        }
        if self._gpu_done is not None:
            metrics["gpu_starved_pct"] = 100.0 * self._starved / self._steps
        size = _batch_size(trainer, batch)
        if size is not None:
            metrics["samples_per_sec"] = size * trainer.world_size / step
        if self._peak is not None:

            def utilization(*purposes):
                flops = self._counter.total(*purposes, bf16_equivalent=True)
                return 100.0 * flops / step / self._peak

            metrics["mfu_pct"] = utilization("model")
            metrics["hfu_pct"] = utilization()
            if self._counter.total("probe"):
                metrics["mfu_with_probes_pct"] = utilization("model", "probe")
        measured = self._meter.read() if self._meter is not None else None
        if measured is not None:
            metrics["tfu_pct"] = 100.0 * measured[0]
            self._clock = measured[1]
        waited = self._communication_wait()
        if waited is not None:
            metrics["comm_wait_pct"] = min(100.0, 100.0 * waited / step)
        return metrics

    def _communication_wait(self) -> Optional[float]:
        """Seconds per step in which gradients travel and nothing is computed."""
        if self._ddp is None:
            return None
        try:
            # DDP times one step in 100 by itself, with GPU events.
            data = self._ddp._get_ddp_logging_data()
            travel = data["backward_comm_time"]
            return max(0, travel - data["backward_compute_comm_overlap_time"]) / 1e9
        except Exception:  # a private API of PyTorch
            return None

    def _describe_flops(self) -> None:
        """Log what one training step is made of, and what is missing from it."""
        counter, everything = self._counter, self._counter.total()
        precisions = sorted({p for _, p in counter.flops}, key=counter.share)[::-1]
        text = ", ".join(f"{100 * counter.share(p):.3g}% {p}" for p in precisions)
        logging.info(
            f"  MFUMonitor: {self.flops_per_step / 1e12:.3f} TFLOP per step ({text})"
        )
        for purpose, name in (
            ("probe", "online probes"),
            ("recomputed", "work recomputed to save memory"),
        ):
            flops = counter.total(purpose)
            if flops:
                logging.info(
                    f"    not in MFU: {name}, {100 * flops / everything:.2g}% of the FLOPs"
                )
        if counter.uncounted:
            logging.warning(
                f"! not counted, so {self.prefix}mfu_pct is too low: "
                f"{', '.join(sorted(counter.uncounted))}"
            )
        if "transformer_engine" in sys.modules:
            logging.warning(
                "! Transformer Engine's kernels cannot be counted: read "
                f"{self.prefix}tfu_pct instead of {self.prefix}mfu_pct"
            )

    def _advise(self) -> None:
        """Say what limits the speed, and what to do about it."""
        metrics, warn = self._last_metrics, logging.warning
        waited = 100.0 * self._total_waited / self._total_elapsed
        if metrics.get("gpu_starved_pct", 0) > 50:
            if waited > 50:
                warn(
                    "! the GPU waits for data: use more data workers, or move the "
                    "augmentations to the GPU with gpu_transform"
                )
            else:
                warn(
                    "! the GPU waits for Python: use a larger batch, or fewer callbacks "
                    "and logged values"
                )
        if metrics.get("comm_wait_pct", 0) > 10:
            warn(
                f"! {metrics['comm_wait_pct']:.0f}% of the time goes to waiting for "
                "gradients from other GPUs: use a larger batch, or check the network"
            )
        if self._peak is not None and self._counter.share("fp32") > 0.2:
            warn(
                f"! {100 * self._counter.share('fp32'):.0f}% of the FLOPs are in FP32: "
                'use precision="bf16-mixed" if the model allows it'
            )
        tfu, hfu = metrics.get("tfu_pct"), metrics.get("hfu_pct")
        if tfu is None or hfu is None:
            return
        if self._clock < 0.9:
            logging.info(
                f"  the GPU runs at {100 * self._clock:.0f}% of its reference clock: it "
                "is at its power or temperature limit"
            )
        if tfu > 10 and tfu > 2 * hfu:
            warn(
                f"! the GPU does {tfu / hfu:.1f}x the matrix work that was counted: a "
                "custom kernel may be missing from the MFU, or kernels pad a lot"
            )
        elif hfu > 10 and hfu > 1.25 * tfu:
            warn(
                f"! {hfu:.0f}% was counted but the GPU measured {tfu:.0f}%: the MFU is "
                "too high (other peak FLOP/s, or less work than in the counted batch)"
            )

    def _log_summary(self, when: str) -> None:
        """Say in words how fast training is."""
        step = self._total_elapsed / self._total_steps
        text = f"  MFUMonitor, {when}: {1e3 * step:.1f} ms per step"
        if self._peak is not None:
            flops = self._counter.total("model", bf16_equivalent=True)
            text += f", {100 * flops / step / self._peak:.1f}% MFU"
        if "tfu_pct" in self._last_metrics:
            text += f", {self._last_metrics['tfu_pct']:.1f}% TFU (measured by the GPU)"
        if self._gpu_done is not None:
            starved = 100.0 * self._total_starved / self._total_steps
            text += f", GPU out of work in {starved:.0f}% of the steps"
        logging.info(text)

    def on_fit_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if self._meter is not None:
            self._meter.pause()
        if self._total_steps:
            self._log_summary(f"average of {self._total_steps} steps")

    def on_validation_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self._validation_start = time.perf_counter()
        if self._meter is not None:
            self._meter.pause()

    def on_validation_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if self._last_end is not None:
            self._last_end += time.perf_counter() - self._validation_start
            if self._meter is not None:
                self._meter.resume()

    def on_exception(
        self, trainer: Trainer, pl_module: LightningModule, exception: BaseException
    ) -> None:
        self._stop_counting()

    def _stop_counting(self) -> None:
        if self._counting:
            self._counting = False
            self._counter.__exit__(None, None, None)
