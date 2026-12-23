"""SwAV: Unsupervised Learning of Visual Features by Contrasting Cluster Assignments.

Caron et al., NeurIPS 2020. https://arxiv.org/abs/2006.09882

Example::

    import stable_pretraining as spt

    model = spt.methods.SwAV("resnet18", low_resolution=True)
"""

from .forward import swav, swav_joint
from .method import SwAV, SwAVOutput, _projector  # noqa: F401

__all__ = ["SwAV", "SwAVOutput", "swav", "swav_joint"]
