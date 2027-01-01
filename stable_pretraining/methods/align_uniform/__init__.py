"""Alignment and Uniformity: contrastive learning on the hypersphere.

Wang and Isola, ICML 2020. https://arxiv.org/abs/2005.10242

Example::

    import stable_pretraining as spt

    model = spt.methods.AlignUniform(encoder_name="resnet18", low_resolution=True)
"""

from .forward import align_uniform
from .loss import AlignUniformLoss
from .method import AlignUniform, AlignUniformOutput

__all__ = ["AlignUniform", "AlignUniformLoss", "AlignUniformOutput", "align_uniform"]
