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

**Runtime workarounds**

Both strategies apply two workarounds once the model is on the device:

* In eager mode ``torch-neuronx`` does not write BatchNorm running statistics
  back, so evaluation and checkpoints would keep their initial values. When a
  one-off check on the device finds them stuck, the running statistics of every
  BatchNorm layer (``SyncBatchNorm`` across ranks) are updated from the batch
  after each training forward. Nothing is added when the check passes.
* A seed set before the device was initialized (e.g. ``seed_everything``) does
  not reach the on-device random generator, so it is set again.
"""

import os
from typing import Any, Union

import torch
import torch.distributed as dist
from lightning.pytorch.accelerators import Accelerator
from lightning.pytorch.plugins.precision import MixedPrecision
from lightning.pytorch.strategies import DDPStrategy, SingleDeviceStrategy
from loguru import logger as logging
from omegaconf import ListConfig

__all__ = [
    "NeuronAccelerator",
    "NeuronDDPStrategy",
    "NeuronSingleDeviceStrategy",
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


def _check_device_count(count: int) -> int:
    """Warn when ``torch-neuronx`` collectives cannot span ``count`` processes.

    They accept 2, 4, 8, 16 or a multiple of 32 ranks; other counts fail at the
    first barrier with ``Failed to execute the device barrier``.
    """
    if count > 1 and count not in (2, 4, 8, 16) and count % 32:
        logging.warning(
            f"devices={count}: torch-neuronx collectives support 2, 4, 8, 16 or a "
            "multiple of 32 processes, so DDP is expected to fail at the first barrier."
        )
    return count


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
            return _check_device_count(NeuronAccelerator.auto_device_count())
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
        return _check_device_count(count)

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


def _batchnorm_stats_update_on(device: torch.device) -> bool:
    """Whether a training-mode BatchNorm on ``device`` updates its running mean."""
    bn = torch.nn.BatchNorm1d(1).to(device).train()
    with torch.no_grad():
        bn(
            torch.full((4, 1), 2.0, device=device)
            + torch.arange(4.0, device=device)[:, None]
        )
    return bool(bn.running_mean.cpu().abs().sum() > 0)


@torch.no_grad()
def _update_batchnorm_stats(module, inputs, output) -> None:
    """Forward hook that does the running-statistics update BatchNorm skipped."""
    if not (module.training and module.track_running_stats):
        return
    if torch.compiler.is_compiling():  # compiled BatchNorm updates them itself
        return
    x = inputs[0].detach().float().transpose(0, 1).flatten(1)  # (C, N * spatial)
    count = torch.tensor(float(x.size(1)), device=x.device)
    total, total_sq = x.sum(1), x.square().sum(1)
    if (
        isinstance(module, torch.nn.SyncBatchNorm)
        and dist.is_available()
        and dist.is_initialized()
    ):
        group = module.process_group or dist.group.WORLD
        packed = torch.cat([total, total_sq, count[None]])
        dist.all_reduce(packed, group=group)
        total, total_sq, count = packed[: x.size(0)], packed[x.size(0) : -1], packed[-1]
    mean = total / count
    var = (total_sq - count * mean.square()) / (count - 1).clamp_min(1)
    if module.momentum is None:  # cumulative moving average
        factor = 1.0 / float(module.num_batches_tracked.item())
    else:
        factor = module.momentum
    # The device's BatchNorm keeps the buffers in the autograd graph although
    # training-mode backward never reads them. Updating through ``.data`` leaves
    # their version counter alone, so backward does not reject the change.
    module.running_mean.data.lerp_(mean.to(module.running_mean.dtype), factor)
    module.running_var.data.lerp_(var.to(module.running_var.dtype), factor)


def apply_neuron_workarounds(model: torch.nn.Module, device: torch.device) -> list:
    """Work around ``torch-neuronx`` runtime gaps for ``model`` on ``device``.

    Sets the on-device seed again and, when the device fails to update
    BatchNorm running statistics, hooks every BatchNorm layer to update them.

    Args:
        model: Module already moved to ``device``.
        device: The Neuron device.

    Returns:
        list: The hook handles added (empty when none were needed).
    """
    neuron = getattr(torch, NEURON_DEVICE_TYPE, None)
    if neuron is not None and neuron.is_initialized():
        neuron.manual_seed_all(neuron.initial_seed())
    layers = [
        m
        for m in model.modules()
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)
        and m.track_running_stats
    ]
    if not layers or _batchnorm_stats_update_on(device):
        return []
    logging.info(
        f"  Neuron: updating BatchNorm running statistics for {len(layers)} layer(s)"
    )
    return [m.register_forward_hook(_update_batchnorm_stats) for m in layers]


class _NeuronWorkarounds:
    """Strategy mixin: :func:`apply_neuron_workarounds` on setup, undone on teardown."""

    _neuron_hooks: list = []

    def setup(self, trainer) -> None:
        super().setup(trainer)
        if self.root_device.type == NEURON_DEVICE_TYPE:
            self._neuron_hooks = apply_neuron_workarounds(
                self.lightning_module, self.root_device
            )

    def teardown(self) -> None:
        # the hooks must not follow the model to another device after training
        for handle in self._neuron_hooks:
            handle.remove()
        self._neuron_hooks = []
        neuron = getattr(torch, NEURON_DEVICE_TYPE, None)
        if neuron is not None and neuron.is_initialized():
            neuron.synchronize()  # finish queued device work before shutdown
        super().teardown()


class NeuronSingleDeviceStrategy(_NeuronWorkarounds, SingleDeviceStrategy):
    """Single Neuron device."""


class NeuronDDPStrategy(_NeuronWorkarounds, DDPStrategy):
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
) -> Union[NeuronSingleDeviceStrategy, NeuronDDPStrategy]:
    """Build the strategy bound to the Neuron device(s).

    Args:
        devices: Number of Neuron devices on the host.
        **kwargs: Forwarded to :class:`NeuronDDPStrategy` when ``devices > 1``.

    Returns:
        A single-device strategy on ``neuron:0`` for one device, DDP otherwise.
    """
    if devices > 1:
        return NeuronDDPStrategy(**kwargs)
    return NeuronSingleDeviceStrategy(device=f"{NEURON_DEVICE_TYPE}:0")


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
