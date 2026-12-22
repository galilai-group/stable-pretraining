"""iGPT: autoregressive image modelling (AIM-style next-patch regression).

The implementation follows AIM, El-Nouby et al., "Scalable Pre-training of Large
Autoregressive Image Models", ICML 2024. https://arxiv.org/abs/2401.08541
It keeps the spirit of the original iGPT (Chen et al., "Generative Pretraining
from Pixels", ICML 2020) while regressing patches instead of pixel clusters.

Example::

    import stable_pretraining as spt

    model = spt.methods.iGPT(encoder_name="vit_small_patch16_224")
"""

from .forward import igpt
from .method import iGPT, iGPTOutput

__all__ = ["iGPT", "iGPTOutput", "igpt"]
