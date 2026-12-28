"""Huawei Ascend NPU support through ``torch_npu`` (experimental, not validated).

**How a user asks for it**

A single trainer-config switch, as for TPU::

    trainer:
      accelerator: npu
      devices: 1
      precision: bf16-mixed

:class:`~stable_pretraining.Manager` rewrites that config through
:func:`resolve_npu_trainer_config`. With a pre-built ``pl.Trainer`` pass the
pieces explicitly::

    pl.Trainer(
        accelerator=NPUAccelerator(),
        strategy=make_npu_strategy(),
        plugins=[make_npu_precision()],
    )

Lightning has no NPU accelerator, its DDP strategy picks ``gloo`` for any
device that is not CUDA, and its mixed-precision plugin autocasts on CUDA unless
told otherwise, hence the three explicit objects.

**Operator compile mode**

On some ``torch_npu`` stacks the default is ``jit_compile=False``, where
``GroupNorm`` backward returns wrong gradients and ``torch.linalg.vector_norm``
(and so ``clip_grad_norm_``) fails with error 561000. :meth:`NPUAccelerator.setup_device`
therefore switches to ``jit_compile=True`` before the first NPU operator. Set
``SPT_NPU_JIT_COMPILE=0`` to keep the stack's default.
"""

import os
from typing import Any, Union

import torch
from lightning.pytorch.accelerators import Accelerator
from lightning.pytorch.plugins.precision import MixedPrecision
from lightning.pytorch.strategies import DDPStrategy, SingleDeviceStrategy
from loguru import logger as logging
from omegaconf import ListConfig

__all__ = [
    "NPUAccelerator",
    "NPUDDPStrategy",
    "NPUSingleDeviceStrategy",
    "is_npu_available",
    "make_npu_strategy",
    "make_npu_precision",
    "resolve_npu_trainer_config",
    "NPU_DEVICE_TYPE",
]

NPU_DEVICE_TYPE = "npu"
NPU_PROCESS_GROUP_BACKEND = "hccl"

_TARGET_PREFIX = "stable_pretraining.utils.npu."
_DDP_STRATEGIES = {
    "ddp": {},
    "ddp_find_unused_parameters_true": {"find_unused_parameters": True},
    "ddp_find_unused_parameters_false": {"find_unused_parameters": False},
}


def _npu_module():
    """``torch.npu`` once ``torch_npu`` is imported, else ``None``."""
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return None
    return getattr(torch, "npu", None)


def is_npu_available() -> bool:
    """Return ``True`` when ``torch_npu`` is installed and an NPU is usable.

    Returns:
        bool: ``True`` if ``torch.npu`` reports at least one device.
    """
    npu = _npu_module()
    return npu is not None and npu.is_available()


def _enable_jit_compile() -> None:
    """Switch ``torch_npu`` to ``jit_compile=True`` unless the user opted out."""
    if os.environ.get("SPT_NPU_JIT_COMPILE", "1").strip().lower() in ("0", "false"):
        return
    npu = _npu_module()
    if npu is not None and hasattr(npu, "set_compile_mode"):
        npu.set_compile_mode(jit_compile=True)


class NPUAccelerator(Accelerator):
    """Lightning accelerator for Huawei Ascend NPUs via ``torch_npu``."""

    def setup_device(self, device: torch.device) -> None:
        if device.type != NPU_DEVICE_TYPE:
            raise ValueError(f"Device should be an NPU device, got {device} instead.")
        _enable_jit_compile()
        _npu_module().set_device(device)

    def get_device_stats(self, device: Union[str, torch.device]) -> dict[str, Any]:
        return {}

    def teardown(self) -> None:
        pass

    @staticmethod
    def parse_devices(devices: Any) -> int:
        if devices in (None, "auto", -1, "-1"):
            return NPUAccelerator.auto_device_count()
        if isinstance(devices, (list, tuple, ListConfig)):
            # ranks always map to devices 0..n-1, so a subset cannot be honored
            if list(devices) != list(range(len(devices))):
                raise ValueError(
                    f"`devices={list(devices)}` is not supported on NPU; pass a "
                    "count and select cards with ASCEND_RT_VISIBLE_DEVICES."
                )
            devices = len(devices)
        count = int(devices)
        if count < 1:
            raise ValueError(f"`devices={devices!r}` is not a valid device count.")
        return count

    @staticmethod
    def get_parallel_devices(devices: int) -> list[torch.device]:
        return [torch.device(NPU_DEVICE_TYPE, i) for i in range(devices)]

    @staticmethod
    def auto_device_count() -> int:
        npu = _npu_module()
        return npu.device_count() if npu is not None else 0

    @staticmethod
    def is_available() -> bool:
        return is_npu_available()

    @staticmethod
    def name() -> str:
        return NPU_DEVICE_TYPE


class NPUSingleDeviceStrategy(SingleDeviceStrategy):
    """Single NPU device."""


class NPUDDPStrategy(DDPStrategy):
    """DDP across NPUs over HCCL, one process per device."""

    def determine_ddp_device_ids(self) -> None:
        # anything else makes Lightning wrap the model inside a CUDA stream
        return None

    def _get_process_group_backend(self) -> str:
        return self._process_group_backend or NPU_PROCESS_GROUP_BACKEND


def make_npu_strategy(
    devices: int = 1, **kwargs
) -> Union[NPUSingleDeviceStrategy, NPUDDPStrategy]:
    """Build the strategy bound to the NPU device(s).

    Args:
        devices: Number of NPUs on the host.
        **kwargs: Forwarded to :class:`NPUDDPStrategy` when ``devices > 1``.

    Returns:
        A single-device strategy on ``npu:0`` for one device, DDP otherwise.
    """
    if devices > 1:
        return NPUDDPStrategy(**kwargs)
    return NPUSingleDeviceStrategy(device=f"{NPU_DEVICE_TYPE}:0")


def make_npu_precision(precision: str = "bf16-mixed") -> MixedPrecision:
    """Build a mixed-precision plugin that autocasts on the NPU.

    Args:
        precision: Lightning precision flag, ``"bf16-mixed"`` on NPU.

    Returns:
        MixedPrecision: A precision plugin with ``device="npu"``.
    """
    return MixedPrecision(precision, device=NPU_DEVICE_TYPE)


def resolve_npu_trainer_config(cfg) -> None:
    """Rewrite an ``accelerator: npu`` trainer config in place.

    Replaces the accelerator string with an :class:`NPUAccelerator`, an unset,
    ``"auto"`` or ``"ddp*"`` strategy with :func:`make_npu_strategy`, and a
    mixed precision flag with :func:`make_npu_precision`. ``16-mixed`` becomes
    ``bf16-mixed``: fp16 loss scaling is untested on NPU. Entries are nested
    ``_target_`` dicts so they also fit in a ``DictConfig``.

    Args:
        cfg: Trainer config (``dict`` or ``DictConfig``) with ``accelerator: npu``.

    Raises:
        ValueError: For a strategy name other than DDP on several devices.
    """
    devices = NPUAccelerator.parse_devices(cfg.get("devices", None))
    cfg["accelerator"] = {"_target_": _TARGET_PREFIX + "NPUAccelerator"}
    cfg["devices"] = devices
    strategy = cfg.get("strategy", None)
    if strategy is None or strategy == "auto" or str(strategy) in _DDP_STRATEGIES:
        cfg["strategy"] = {
            "_target_": _TARGET_PREFIX + "make_npu_strategy",
            "devices": devices,
            **(_DDP_STRATEGIES.get(str(strategy), {}) if devices > 1 else {}),
        }
    elif isinstance(strategy, str) and devices > 1:
        raise ValueError(
            f"strategy={strategy!r} is not supported on multiple NPUs; use `ddp`."
        )

    precision = str(cfg.get("precision", None))
    if precision in ("16", "16-mixed"):
        logging.warning(
            "! precision=16-mixed is untested on NPU; using bf16-mixed instead."
        )
    if precision in ("16", "16-mixed", "bf16", "bf16-mixed"):
        del cfg["precision"]
        plugins = cfg.get("plugins", None) or []
        if not isinstance(plugins, (list, tuple, ListConfig)):
            plugins = [plugins]
        cfg["plugins"] = [
            *plugins,
            {"_target_": _TARGET_PREFIX + "make_npu_precision"},
        ]
    logging.info("  trainer.accelerator → Huawei Ascend NPU (torch_npu)")
