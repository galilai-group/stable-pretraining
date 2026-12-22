"""SigLIP: Sigmoid Loss for Language Image Pre-Training.

Zhai et al., ICCV 2023. https://arxiv.org/abs/2303.15343

Example::

    import stable_pretraining as spt

    model = spt.methods.SigLIP()  # random-init ViT-B/16 image + text towers
    out = model(images=images, input_ids=input_ids)
    out.loss.backward()
"""

from .forward import siglip
from .method import SigLIP, SigLIPOutput

__all__ = ["SigLIP", "SigLIPOutput", "siglip"]
