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
to the number of chips on the host. Workers have to be started together, with
their rank in the environment, before any of them touches a chip. ``torch_tpu``
documents two ways (``docs/distributed_support.md`` in its repository), and both
work here.

From the shell::

    eval $(python -m torch.tpu.distributed | sed 's/^/export /')
    torchrun --nproc_per_node=$WORLD_SIZE train.py

From Python, which :class:`~stable_pretraining.Manager` does for a plain
``python train.py``: :func:`launch_tpu_workers` calls
``torch.tpu.distributed.set_tpu_launch_env`` and starts the workers with
``torch.distributed.launcher.elastic_launch``. With a pre-built ``pl.Trainer``
call it yourself as the first statement of the script.
"""

import os
import signal
import sys
import uuid
import warnings
from typing import Any, Union

import torch
from lightning.fabric.utilities.imports import _IS_INTERACTIVE
from lightning.pytorch.accelerators import Accelerator
from lightning.pytorch.plugins.precision import MixedPrecision
from lightning.pytorch.strategies import DDPStrategy, SingleDeviceStrategy
from torch.distributed.launcher.api import LaunchConfig, elastic_launch
from loguru import logger as logging
from omegaconf import ListConfig

__all__ = [
    "TPUAccelerator",
    "TPUDDPStrategy",
    "is_tpu_available",
    "launch_tpu_workers",
    "make_tpu_strategy",
    "make_tpu_precision",
    "resolve_tpu_trainer_config",
    "TPU_DEVICE_TYPE",
]

TPU_DEVICE_TYPE = "tpu"

_TARGET_PREFIX = "stable_pretraining.utils.tpu."
_COMPILE_CACHE_ENV = "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT"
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


def _default_compile_cache() -> None:
    """Point ``torch_tpu``'s persistent compilation cache at the spt cache dir.

    Only read when the TPU backend initialises, so this has to run before the
    first device touch. An already set variable is kept.
    """
    from .._config import get_config

    os.environ.setdefault(
        _COMPILE_CACHE_ENV, os.path.join(get_config().cache_dir, "torch_tpu_cache")
    )


class TPUAccelerator(Accelerator):
    """Lightning accelerator for Google TPU chips via ``torch_tpu``."""

    def setup_device(self, device: torch.device) -> None:
        if device.type != TPU_DEVICE_TYPE:
            raise ValueError(f"Device should be a TPU, got {device} instead.")
        _default_compile_cache()

    def get_device_stats(self, device: Union[str, torch.device]) -> dict[str, Any]:
        return {
            "memory_allocated": torch.accelerator.memory_allocated(),
            "max_memory_allocated": torch.accelerator.max_memory_allocated(),
            "memory_reserved": torch.accelerator.memory_reserved(),
        }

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
    """DDP across TPU chips, one externally started worker per chip.

    Lightning's own launchers start the workers after the calling process has
    touched a chip, which is too late for ``torch_tpu``, so they are refused.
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
                "Multi-chip TPU workers must be started before the Trainer is "
                "built. Either call "
                f"`stable_pretraining.utils.tpu.launch_tpu_workers({self.num_processes})`"
                " as the first statement of the script, or use torchrun:\n"
                "  eval $(python -m torch.tpu.distributed | sed 's/^/export /')\n"
                "  torchrun --nproc_per_node=$WORLD_SIZE <script>"
            )
        super()._configure_launcher()


def launch_tpu_workers(devices: int) -> None:
    """Run this command once per TPU chip and exit when the workers finish.

    Follows ``torch_tpu``'s recipe for launching from Python: the calling
    process sets the launch environment, then starts the workers with
    ``elastic_launch`` (what ``torchrun`` uses). Does nothing for one chip or
    inside an already launched worker, so a ``torchrun`` launch is untouched.
    Must run before anything touches the TPU.

    Args:
        devices: Number of TPU chips, one worker each.

    Raises:
        RuntimeError: In a notebook or a multi-task SLURM step, where the
            command cannot be re-run per chip, or when this process has already
            touched the TPU.
    """
    _default_compile_cache()
    if devices <= 1 or "LOCAL_RANK" in os.environ:
        return
    if _IS_INTERACTIVE or int(os.environ.get("SLURM_NTASKS", 1)) > 1:
        raise RuntimeError(
            "Multi-chip TPU workers cannot be started from a notebook or from "
            "a multi-task SLURM step. Run the script with torchrun instead:\n"
            "  eval $(python -m torch.tpu.distributed | sed 's/^/export /')\n"
            "  torchrun --nproc_per_node=$WORLD_SIZE <script>"
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # experimental-API notice
        initialized = torch.tpu.is_initialized()
    if initialized:
        raise RuntimeError(
            "This process already touched the TPU, so the per-chip workers "
            "cannot acquire it. Move every TPU or seeding call (e.g. "
            "`seed_everything`) after `launch_tpu_workers` / into the Manager, "
            "or use torchrun."
        )
    import __main__

    torch.tpu.distributed.set_tpu_launch_env(nproc_per_node=devices)
    spec = getattr(__main__, "__spec__", None)
    script = [sys.argv[0]] if spec is None else ["-m", spec.name]
    config = LaunchConfig(
        min_nodes=1,
        max_nodes=1,
        nproc_per_node=devices,
        run_id=str(uuid.uuid4()),
        rdzv_backend="c10d",
        rdzv_endpoint="localhost:0",
        max_restarts=0,
    )
    logging.info(f"  multi-chip TPU: starting {devices} workers")
    elastic_launch(config, sys.executable)("-u", *script, *sys.argv[1:])
    sys.exit(0)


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
