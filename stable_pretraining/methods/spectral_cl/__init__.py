"""SpectralCL: self-supervised learning with the spectral contrastive loss.

HaoChen et al., NeurIPS 2021. https://arxiv.org/abs/2106.04156

Example::

    import stable_pretraining as spt

    model = spt.methods.SpectralCL(encoder_name="resnet18", low_resolution=True)
"""

from stable_pretraining.losses import SpectralContrastiveLoss  # noqa: F401  (legacy path)

from .forward import spectral
from .method import SpectralCL, SpectralCLOutput

__all__ = ["SpectralCL", "SpectralCLOutput", "spectral"]
