"""Google TPU support through ``torch_tpu`` (experimental, single chip).

**How a user asks for it**

Exactly like a GPU — a single trainer-config switch::

    trainer:
      accelerator: tpu
      devices: 1
      precision: bf16-mixed

:class:`~stable_pretraining.Manager` rewrites that config through
:func:`resolve_tpu_trainer_config`. With a pre-built ``pl.Trainer`` pass the
pieces explicitly::

    pl.Trainer(
        accelerator=TPUAccelerator(),
        strategy=make_tpu_strategy(),
        plugins=[make_tpu_precision()],
    )

Lightning's own ``accelerator="tpu"`` still targets the deprecated ``torch_xla``,
and its ``"auto"`` strategy and mixed-precision plugin assume CPU or CUDA for any
other accelerator, hence the three explicit objects.
"""

import signal
from typing import Any, Union

import torch
from lightning.pytorch.accelerators import Accelerator
from lightning.pytorch.plugins.precision import MixedPrecision
from lightning.pytorch.strategies import SingleDeviceStrategy
from loguru import logger as logging
from omegaconf import ListConfig

__all__ = [
    "TPUAccelerator",
    "is_tpu_available",
    "make_tpu_strategy",
    "make_tpu_precision",
    "resolve_tpu_trainer_config",
    "TPU_DEVICE_TYPE",
]

TPU_DEVICE_TYPE = "tpu"

_TARGET_PREFIX = "stable_pretraining.utils.tpu."


def is_tpu_available() -> bool:
    """Return ``True`` when ``torch_tpu`` is installed and a TPU is usable.

    Returns:
        bool: ``True`` if the current ``torch.accelerator`` device is a TPU.
    """
    try:
        import torch_tpu  # noqa: F401
    except ImportError:
        return False
    accelerator = getattr(torch, "accelerator", None)
    if accelerator is None or not accelerator.is_available():
        return False
    return accelerator.current_accelerator().type == TPU_DEVICE_TYPE


class TPUAccelerator(Accelerator):
    """Lightning accelerator for a single Google TPU chip via ``torch_tpu``."""

    def setup_device(self, device: torch.device) -> None:
        if device.type != TPU_DEVICE_TYPE:
            raise ValueError(f"Device should be a TPU, got {device} instead.")

    def get_device_stats(self, device: Union[str, torch.device]) -> dict[str, Any]:
        return {}

    def setup(self, trainer) -> None:
        self._trainer = trainer

    def teardown(self) -> None:
        # libtpu installs a native SIGPROF handler that Python reports as
        # SIG_DFL. Lightning restores every signal after teardown, which would
        # reset it to "terminate" while libtpu's profiling timer keeps firing.
        connector = getattr(getattr(self, "_trainer", None), "_signal_connector", None)
        handlers = getattr(connector, "_original_handlers", None)
        if handlers:
            handlers.pop(signal.SIGPROF, None)

    @staticmethod
    def parse_devices(devices: Any) -> int:
        if devices in (None, "auto", 1, "1", [0]):
            return 1
        raise ValueError(
            f"TPU support is single-chip for now, got `devices={devices!r}`. "
            "Use `devices=1`."
        )

    @staticmethod
    def get_parallel_devices(devices: int) -> list[torch.device]:
        return [torch.device(TPU_DEVICE_TYPE, i) for i in range(devices)]

    @staticmethod
    def auto_device_count() -> int:
        return 1

    @staticmethod
    def is_available() -> bool:
        return is_tpu_available()

    @staticmethod
    def name() -> str:
        return TPU_DEVICE_TYPE


def make_tpu_strategy() -> SingleDeviceStrategy:
    """Build the single-device strategy bound to the TPU.

    Returns:
        SingleDeviceStrategy: A strategy whose root device is ``tpu:0``.
    """
    return SingleDeviceStrategy(device=f"{TPU_DEVICE_TYPE}:0")


def make_tpu_precision(precision: str = "bf16-mixed") -> MixedPrecision:
    """Build a mixed-precision plugin that autocasts on the TPU.

    Args:
        precision: Lightning precision flag, ``"bf16-mixed"`` on TPU.

    Returns:
        MixedPrecision: A precision plugin with ``device="tpu"``.
    """
    return MixedPrecision(precision, device=TPU_DEVICE_TYPE)


def resolve_tpu_trainer_config(cfg) -> None:
    """Rewrite a ``accelerator: tpu`` trainer config in place for ``torch_tpu``.

    Replaces the accelerator string with a :class:`TPUAccelerator`, an unset or
    ``"auto"`` strategy with :func:`make_tpu_strategy`, and a mixed precision
    flag with :func:`make_tpu_precision`. ``16-mixed`` becomes ``bf16-mixed``,
    the same substitution Lightning makes on CPU. Entries are nested
    ``_target_`` dicts so they also fit in a ``DictConfig``.

    Args:
        cfg: Trainer config (``dict`` or ``DictConfig``) with ``accelerator: tpu``.
    """
    cfg["accelerator"] = {"_target_": _TARGET_PREFIX + "TPUAccelerator"}
    if cfg.get("strategy", None) in (None, "auto"):
        cfg["strategy"] = {"_target_": _TARGET_PREFIX + "make_tpu_strategy"}

    precision = str(cfg.get("precision", None))
    if precision in ("16", "16-mixed"):
        logging.warning(
            "! precision=16-mixed is not supported on TPU; using bf16-mixed instead."
        )
    if precision in ("16", "16-mixed", "bf16", "bf16-mixed"):
        del cfg["precision"]
        plugins = cfg.get("plugins", None) or []
        if not isinstance(plugins, (list, tuple, ListConfig)):
            plugins = [plugins]
        cfg["plugins"] = [*plugins, {"_target_": _TARGET_PREFIX + "make_tpu_precision"}]
    logging.info("  trainer.accelerator → TPU (torch_tpu)")
