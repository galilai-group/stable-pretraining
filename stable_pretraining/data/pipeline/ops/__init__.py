"""Transform ops, grouped by concern: ``base`` (``Op``), ``spatial``, ``photometric``, ``convert``, ``patch``, ``temporal``, ``fitted``."""

from .augment import (
    RandomAdjustSharpness,
    RandomAutocontrast,
    RandomChannelPermutation,
    RandomEqualize,
    RandomErasing,
    RandomInvert,
    RandomPosterize,
)
from .base import (
    Op,
    _broadcast_batch_param,
    _is_torch_tensor,
    device_param,
    staged_params,
)
from .callables import _UnmarkedCallable
from .convert import RGB, ToImage
from .fitted import FittedOp, PercentileScaler, ZScoreScaler, _reshape_channel_stat
from .geometric import RandomAffine, RandomPerspective, RandomRotation
from .patch import PatchMask, PatchMask1D, PatchMask2D, PatchMask3D
from .photometric import (
    ColorJitter,
    GaussianBlur,
    Grayscale,
    Normalize,
    Solarize,
    _adjust_hue_torch,
)
from .randaugment import RandAugment
from .spatial import CenterCrop, Flip, RandomCrop, RandomResizedCrop, Resize
from .temporal import UniformTemporalSubsample, uniform_temporal_indices


__all__ = [
    "CenterCrop",
    "ColorJitter",
    "FittedOp",
    "Flip",
    "GaussianBlur",
    "Grayscale",
    "Normalize",
    "Op",
    "PatchMask",
    "PatchMask1D",
    "PatchMask2D",
    "PatchMask3D",
    "PercentileScaler",
    "RGB",
    "RandAugment",
    "RandomAdjustSharpness",
    "RandomAffine",
    "RandomAutocontrast",
    "RandomChannelPermutation",
    "RandomCrop",
    "RandomEqualize",
    "RandomErasing",
    "RandomInvert",
    "RandomPerspective",
    "RandomPosterize",
    "RandomResizedCrop",
    "RandomRotation",
    "Resize",
    "Solarize",
    "ToImage",
    "UniformTemporalSubsample",
    "ZScoreScaler",
    "_UnmarkedCallable",
    "_adjust_hue_torch",
    "_broadcast_batch_param",
    "device_param",
    "staged_params",
    "_is_torch_tensor",
    "_reshape_channel_stat",
    "uniform_temporal_indices",
]
