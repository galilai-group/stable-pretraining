"""JEM: Scalable Patch-Level Self-Supervised Learning.

Seitzer et al., 2026. https://arxiv.org/abs/2610.10013

Example::

    import stable_pretraining as spt

    model = spt.methods.JEM("vit_small_patch16_224")
    out = model(view1, view2)  # view2 shares view1's patch grid
    out.loss.backward()
"""

from .forward import jem
from .loss import JEMLoss
from .method import JEM, JEMOutput

__all__ = ["JEM", "JEMLoss", "JEMOutput", "jem"]
