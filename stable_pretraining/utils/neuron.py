"""AWS Trainium support through the PyTorch-native ``torch-neuronx`` (experimental).

**How a user asks for it**

Exactly like a GPU — a single trainer-config switch::

    trainer:
      accelerator: neuron
      devices: 1
      precision: bf16-mixed

:class:`~stable_pretraining.Manager` rewrites that config through
:func:`resolve_neuron_trainer_config`. With a pre-built ``pl.Trainer`` pass the
pieces explicitly::

    pl.Trainer(
        accelerator=NeuronAccelerator(),
        strategy=make_neuron_strategy(),
        plugins=[make_neuron_precision()],
    )

Lightning has no Neuron accelerator, and its ``"auto"`` strategy and
mixed-precision plugin assume CPU or CUDA for any accelerator it does not know,
hence the three explicit objects. PyTorch/XLA is not used.

**Multiple devices**

One process per Neuron device over DDP (:class:`NeuronDDPStrategy`), started by
Lightning's own launcher, ``torchrun`` or SLURM.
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
    "NeuronAccelerator",
    "NeuronDDPStrategy",
    "is_neuron_available",
    "make_neuron_strategy",
    "make_neuron_precision",
    "resolve_neuron_trainer_config",
    "NEURON_DEVICE_TYPE",
]

NEURON_DEVICE_TYPE = "neuron"

_TARGET_PREFIX = "stable_pretraining.utils.neuron."
_DDP_STRATEGIES = {
    "ddp": {},
    "ddp_find_unused_parameters_true": {"find_unused_parameters": True},
    "ddp_find_unused_parameters_false": {"find_unused_parameters": False},
}


def is_neuron_available() -> bool:
    """Return ``True`` when ``torch-neuronx`` is installed and a device is usable.

    Returns:
        bool: ``True`` if the current ``torch.accelerator`` device is a Neuron device.
    """
    try:
        import torch_neuronx  # noqa: F401
    except ImportError:
        return False
    accelerator = getattr(torch, "accelerator", None)
    if accelerator is None or not accelerator.is_available():
        return False
    return accelerator.current_accelerator().type == NEURON_DEVICE_TYPE


class NeuronAccelerator(Accelerator):
    """Lightning accelerator for AWS Trainium via ``torch-neuronx``."""

    def setup_device(self, device: torch.device) -> None:
        # Lightning calls this before it creates the process group, and
        # torch-neuronx requires an uninitialized runtime at that point, so
        # nothing here may touch the device.
        if device.type != NEURON_DEVICE_TYPE:
            raise ValueError(f"Device should be a Neuron device, got {device} instead.")

    def get_device_stats(self, device: Union[str, torch.device]) -> dict[str, Any]:
        return {}

    def teardown(self) -> None:
        pass

    @staticmethod
    def parse_devices(devices: Any) -> int:
        if devices in (None, "auto", -1, "-1"):
            return NeuronAccelerator.auto_device_count()
        if isinstance(devices, (list, tuple, ListConfig)):
            # ranks always map to devices 0..n-1, so a subset cannot be honored
            if list(devices) != list(range(len(devices))):
                raise ValueError(
                    f"`devices={list(devices)}` is not supported on Neuron; pass a "
                    "count and select cores with NEURON_RT_VISIBLE_CORES."
                )
            devices = len(devices)
        count = int(devices)
        if count < 1:
            raise ValueError(f"`devices={devices!r}` is not a valid device count.")
        return count

    @staticmethod
    def get_parallel_devices(devices: int) -> list[torch.device]:
        # torch-neuronx exposes local rank i's device as ``neuron:i``
        return [torch.device(NEURON_DEVICE_TYPE, i) for i in range(devices)]

    @staticmethod
    def auto_device_count() -> int:
        return torch.accelerator.device_count()

    @staticmethod
    def is_available() -> bool:
        return is_neuron_available()

    @staticmethod
    def name() -> str:
        return NEURON_DEVICE_TYPE


class NeuronDDPStrategy(DDPStrategy):
    """DDP across Neuron devices, one process per device."""

    def determine_ddp_device_ids(self) -> None:
        # anything else makes Lightning wrap the model inside a CUDA stream
        return None

    def setup_distributed(self) -> None:
        # torch-neuronx assigns each process its core from these two variables.
        # torchrun exports both; Lightning's launcher and SLURM do not.
        os.environ.setdefault("LOCAL_RANK", str(self.local_rank))
        os.environ.setdefault("LOCAL_WORLD_SIZE", str(self.num_processes))
        super().setup_distributed()


def make_neuron_strategy(
    devices: int = 1, **kwargs
) -> Union[SingleDeviceStrategy, NeuronDDPStrategy]:
    """Build the strategy bound to the Neuron device(s).

    Args:
        devices: Number of Neuron devices on the host.
        **kwargs: Forwarded to :class:`NeuronDDPStrategy` when ``devices > 1``.

    Returns:
        A single-device strategy on ``neuron:0`` for one device, DDP otherwise.
    """
    if devices > 1:
        return NeuronDDPStrategy(**kwargs)
    return SingleDeviceStrategy(device=f"{NEURON_DEVICE_TYPE}:0")


def make_neuron_precision(precision: str = "bf16-mixed") -> MixedPrecision:
    """Build a mixed-precision plugin that autocasts on the Neuron device.

    Args:
        precision: Lightning precision flag, ``"bf16-mixed"`` on Neuron.

    Returns:
        MixedPrecision: A precision plugin with ``device="neuron"``.
    """
    return MixedPrecision(precision, device=NEURON_DEVICE_TYPE)


def resolve_neuron_trainer_config(cfg) -> None:
    """Rewrite an ``accelerator: neuron`` trainer config in place.

    Replaces the accelerator string with a :class:`NeuronAccelerator`, an unset,
    ``"auto"`` or ``"ddp*"`` strategy with :func:`make_neuron_strategy`, and a
    mixed precision flag with :func:`make_neuron_precision`. ``16-mixed`` becomes
    ``bf16-mixed``. Entries are nested ``_target_`` dicts so they also fit in a
    ``DictConfig``.

    Args:
        cfg: Trainer config (``dict`` or ``DictConfig``) with ``accelerator: neuron``.

    Raises:
        ValueError: For a strategy name other than DDP on several devices.
    """
    devices = NeuronAccelerator.parse_devices(cfg.get("devices", None))
    cfg["accelerator"] = {"_target_": _TARGET_PREFIX + "NeuronAccelerator"}
    cfg["devices"] = devices
    strategy = cfg.get("strategy", None)
    if strategy is None or strategy == "auto" or str(strategy) in _DDP_STRATEGIES:
        cfg["strategy"] = {
            "_target_": _TARGET_PREFIX + "make_neuron_strategy",
            "devices": devices,
            **(_DDP_STRATEGIES.get(str(strategy), {}) if devices > 1 else {}),
        }
    elif isinstance(strategy, str) and devices > 1:
        raise ValueError(
            f"strategy={strategy!r} is not supported on multiple Neuron devices; "
            "use `ddp`."
        )

    precision = str(cfg.get("precision", None))
    if precision in ("16", "16-mixed"):
        logging.warning(
            "! precision=16-mixed is not supported on Neuron; using bf16-mixed instead."
        )
    if precision in ("16", "16-mixed", "bf16", "bf16-mixed"):
        del cfg["precision"]
        plugins = cfg.get("plugins", None) or []
        if not isinstance(plugins, (list, tuple, ListConfig)):
            plugins = [plugins]
        cfg["plugins"] = [
            *plugins,
            {"_target_": _TARGET_PREFIX + "make_neuron_precision"},
        ]
    logging.info("  trainer.accelerator → AWS Neuron (torch-neuronx)")
