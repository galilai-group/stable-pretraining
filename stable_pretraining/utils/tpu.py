"""Google TPU support through ``torch_tpu`` (experimental).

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

**Multiple chips**

One process per chip over DDP (:class:`TPUDDPStrategy`), with ``devices`` equal
to the number of chips on the host. ``torch_tpu`` needs every worker's rank in
the environment before the process first touches a chip, so workers are
started by ``torchrun``. :class:`~stable_pretraining.Manager` re-launches a
plain ``python train.py`` that way (:func:`relaunch_with_torchrun`); with a
pre-built ``pl.Trainer`` do it by hand::

    eval $(python -m torch.tpu.distributed | sed 's/^/export /')
    torchrun --nproc_per_node=$WORLD_SIZE train.py
"""

import os
import signal
import sys
from typing import Any, Union

import torch
from lightning.pytorch.accelerators import Accelerator
from lightning.pytorch.plugins.precision import MixedPrecision
from lightning.pytorch.strategies import DDPStrategy, SingleDeviceStrategy
from loguru import logger as logging
from omegaconf import ListConfig

__all__ = [
    "TPUAccelerator",
    "TPUDDPStrategy",
    "is_tpu_available",
    "make_tpu_strategy",
    "make_tpu_precision",
    "relaunch_with_torchrun",
    "resolve_tpu_trainer_config",
    "TPU_DEVICE_TYPE",
]

TPU_DEVICE_TYPE = "tpu"

_TARGET_PREFIX = "stable_pretraining.utils.tpu."
_DDP_STRATEGIES = {
    "ddp": {},
    "ddp_find_unused_parameters_true": {"find_unused_parameters": True},
    "ddp_find_unused_parameters_false": {"find_unused_parameters": False},
}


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
    """Lightning accelerator for Google TPU chips via ``torch_tpu``."""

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
        if devices in (None, "auto", -1, "-1"):
            return TPUAccelerator.auto_device_count()
        if isinstance(devices, (list, tuple, ListConfig)):
            return len(devices)
        count = int(devices)
        if count < 1:
            raise ValueError(f"`devices={devices!r}` is not a valid TPU chip count.")
        return count

    @staticmethod
    def get_parallel_devices(devices: int) -> list[torch.device]:
        # every process is bound to one chip and addresses it as index 0
        return [torch.device(TPU_DEVICE_TYPE, 0)] * devices

    @staticmethod
    def auto_device_count() -> int:
        # set by torchrun; a single process only ever drives one chip
        return int(os.environ.get("LOCAL_WORLD_SIZE", 1))

    @staticmethod
    def is_available() -> bool:
        return is_tpu_available()

    @staticmethod
    def name() -> str:
        return TPU_DEVICE_TYPE


class TPUDDPStrategy(DDPStrategy):
    """DDP across TPU chips, one ``torchrun`` worker per chip.

    Lightning's own launcher makes the calling process rank 0 and exports no
    ``RANK``, both too late for ``torch_tpu``, so it is refused here.
    """

    @property
    def root_device(self) -> torch.device:
        return torch.device(TPU_DEVICE_TYPE, 0)

    def determine_ddp_device_ids(self) -> None:
        # anything else makes Lightning wrap the model inside a CUDA stream
        return None

    def _configure_launcher(self) -> None:
        if not self.cluster_environment.creates_processes_externally:
            raise RuntimeError(
                "Multi-chip TPU training must be launched with torchrun:\n"
                "  eval $(python -m torch.tpu.distributed | sed 's/^/export /')\n"
                "  torchrun --nproc_per_node=$WORLD_SIZE <script>"
            )
        super()._configure_launcher()


def relaunch_with_torchrun(devices: int) -> None:
    """Replace this process with a ``torchrun`` launch of the same command.

    Does nothing for one chip or inside an already launched worker. Must run
    before anything touches the TPU.

    Args:
        devices: Number of TPU chips, one worker each.
    """
    if devices <= 1 or "LOCAL_RANK" in os.environ:
        return
    import __main__

    torch.tpu.distributed.set_tpu_launch_env(nproc_per_node=devices)
    spec = getattr(__main__, "__spec__", None)
    script = [sys.argv[0]] if spec is None else ["-m", spec.name]
    logging.info(f"  multi-chip TPU: re-launching under torchrun ({devices} workers)")
    sys.stdout.flush()
    sys.stderr.flush()
    os.execv(
        sys.executable,
        [sys.executable, "-m", "torch.distributed.run"]
        + [f"--nproc_per_node={devices}", *script, *sys.argv[1:]],
    )


def make_tpu_strategy(
    devices: int = 1, **kwargs
) -> Union[SingleDeviceStrategy, TPUDDPStrategy]:
    """Build the strategy bound to the TPU.

    Args:
        devices: Number of TPU chips.
        **kwargs: Forwarded to :class:`TPUDDPStrategy` when ``devices > 1``.

    Returns:
        A single-device strategy on ``tpu:0`` for one chip, DDP otherwise.
    """
    if devices > 1:
        return TPUDDPStrategy(**kwargs)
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

    Replaces the accelerator string with a :class:`TPUAccelerator`, an unset,
    ``"auto"`` or ``"ddp*"`` strategy with :func:`make_tpu_strategy`, and a
    mixed precision flag with :func:`make_tpu_precision`. ``16-mixed`` becomes
    ``bf16-mixed``, the same substitution Lightning makes on CPU. Entries are
    nested ``_target_`` dicts so they also fit in a ``DictConfig``.

    Args:
        cfg: Trainer config (``dict`` or ``DictConfig``) with ``accelerator: tpu``.

    Raises:
        ValueError: For a strategy name other than DDP on several chips.
    """
    cfg["accelerator"] = {"_target_": _TARGET_PREFIX + "TPUAccelerator"}
    devices = TPUAccelerator.parse_devices(cfg.get("devices", None))
    strategy = cfg.get("strategy", None)
    if strategy is None or strategy == "auto" or str(strategy) in _DDP_STRATEGIES:
        cfg["strategy"] = {
            "_target_": _TARGET_PREFIX + "make_tpu_strategy",
            "devices": devices,
            **(_DDP_STRATEGIES.get(str(strategy), {}) if devices > 1 else {}),
        }
    elif isinstance(strategy, str) and devices > 1:
        raise ValueError(
            f"strategy={strategy!r} is not supported on multiple TPU chips; use `ddp`."
        )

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
