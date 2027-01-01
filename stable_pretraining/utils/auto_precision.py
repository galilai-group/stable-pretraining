"""Train in bf16 when the user chose no precision, and go back to float32 if it fails."""

import functools
import os
from typing import Optional

import torch
from loguru import logger as logging


def record_trainer_arguments() -> None:
    """Make every ``pl.Trainer`` remember which arguments it was given.

    A Trainer without ``precision`` and one with ``precision="32-true"`` are otherwise
    the same, while only the first may be changed. Nothing else changes.
    """
    import lightning as pl

    from ..data.auto_loader import remember_cpus

    original = pl.Trainer.__init__
    if getattr(original, "_spt_records", False):
        return

    @functools.wraps(original)
    def __init__(self, *args, **kwargs):
        remember_cpus()
        original(self, *args, **kwargs)
        passed = {k for k, v in kwargs.items() if v is not None}
        self._spt_passed = passed | ({"precision"} if args else set())

    __init__._spt_records = True
    pl.Trainer.__init__ = __init__


def why_not_bf16(trainer) -> Optional[str]:
    """Reason to keep the precision of ``trainer``, or ``None`` to use bf16."""
    from .._config import get_config

    if not get_config().auto_speedup:
        return "auto_speedup=False"
    if trainer.strategy.root_device.type != "cuda":
        return "only automatic on CUDA"
    if str(trainer.precision) != "32-true":
        return "your choice"
    passed = getattr(trainer, "_spt_passed", None)
    if passed is None:
        return "the Trainer was created before stable_pretraining was loaded"
    if passed & {"precision", "plugins"} or os.environ.get("PL_TRAINER_PRECISION"):
        return "your choice"
    strategy = type(trainer.strategy).__name__
    if strategy not in ("SingleDeviceStrategy", "DDPStrategy"):
        return f"not automatic with {strategy}"
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        return "this GPU has no bf16"
    return None


def set_precision(trainer, bf16: bool) -> None:
    """Switch ``trainer`` to ``bf16-mixed`` or ``32-true``; the weights are float32."""
    from lightning.pytorch.plugins.precision import MixedPrecision, Precision

    plugin = MixedPrecision("bf16-mixed", "cuda") if bf16 else Precision()
    trainer.strategy.precision_plugin = plugin
    trainer._spt_auto_bf16 = bf16


def forward_or_fall_back(forward, trainer, batch, stage: str):
    """Run ``forward(batch, stage=stage)``, in float32 if automatic bf16 breaks it.

    Some operations (e.g. in ``torch.linalg``) do not support bf16. The run then
    continues in float32, with a warning. An error that float32 has too is raised.
    """
    if not getattr(trainer, "_spt_auto_bf16", False):
        return forward(batch, stage=stage)
    untouched = dict(batch) if isinstance(batch, dict) else batch
    try:
        return forward(batch, stage=stage)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as error:
        with torch.autocast("cuda", enabled=False):
            state = forward(untouched, stage=stage)
        set_precision(trainer, bf16=False)
        reason = (str(error).strip() or type(error).__name__).splitlines()[0]
        logging.warning(
            "! this model does not run in bf16, which was chosen automatically. "
            f"Going on in float32, which is slower: {reason}"
        )
        return state
