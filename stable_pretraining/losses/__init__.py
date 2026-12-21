"""SSL Losses.

This module holds the losses shared across methods, organized by category:

- DINO losses: self-distillation (DINOv1Loss, DINOv2Loss, iBOTPatchLoss)
- Joint embedding losses: contrastive and non-contrastive (BYOL, VICReg,
  Barlow Twins, NT-Xent, SwAV, spectral contrastive)
- Multimodal losses: image-text alignment (CLIP, SigLIP)
- Reconstruction losses: masked prediction (MAE)
- World-model losses (LeWM)
- Utilities: helper functions (sinkhorn_knopp, off_diagonal, NegativeCosineSimilarity, VCRegLoss)

A loss used by a single method lives in that method's folder
(``stable_pretraining/methods/<name>/loss.py``). Every such loss is still
reachable here, e.g. ``stable_pretraining.losses.RINCELoss``, through the lazy
module ``__getattr__`` below.
"""

# DINO self-distillation losses
from .dino import DINOv1Loss, DINOv2Loss, iBOTPatchLoss

# Joint embedding losses
from .joint_embedding import (
    BYOLLoss,
    VICRegLoss,
    BarlowTwinsLoss,
    NTXEntLoss,
    SwAVLoss,
)
from .spectral import SpectralContrastiveLoss

# Multimodal losses
from .multimodal import CLIPLoss, SigLIPLoss

# Reconstruction losses
from .reconstruction import mae, MAELoss

# World model losses
from .world_model import LeWMLoss
from .gramreg import (
    ControllabilityGramRegLoss,
    infer_controllable_subspace,
    temporal_variance_fraction,
)

# Utilities
from .utils import (
    sinkhorn_knopp,
    off_diagonal,
    NegativeCosineSimilarity,
    VCRegLoss,
)

__all__ = [
    # DINO
    "DINOv1Loss",
    "DINOv2Loss",
    "iBOTPatchLoss",
    # Joint embedding
    "BYOLLoss",
    "VICRegLoss",
    "BarlowTwinsLoss",
    "NTXEntLoss",
    "SwAVLoss",
    "SpectralContrastiveLoss",
    # Multimodal
    "CLIPLoss",
    "SigLIPLoss",
    # Reconstruction
    "mae",
    "MAELoss",
    # World models
    "LeWMLoss",
    "ControllabilityGramRegLoss",
    "infer_controllable_subspace",
    "temporal_variance_fraction",
    # Utilities
    "sinkhorn_knopp",
    "off_diagonal",
    "NegativeCosineSimilarity",
    "VCRegLoss",
]


def _method_losses() -> list[str]:
    from stable_pretraining.methods import _registry

    return sorted(_registry.names_from("loss"))


# Losses that live in method folders are public here too (resolved lazily).
__all__ += _method_losses()


def __getattr__(name: str):
    # Losses that live in a method folder (``methods/<name>/loss.py``).
    from stable_pretraining.methods import _registry

    package = _registry.names_from("loss").get(name)
    if package is None:
        # Old submodule paths, e.g. ``stable_pretraining.losses.adnce``.
        from stable_pretraining._compat import moved_names_getattr

        return moved_names_getattr(__name__)(name)
    value = getattr(_registry.import_package(package), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    from stable_pretraining.methods import _registry

    return sorted(set(globals()) | set(_registry.names_from("loss")))
