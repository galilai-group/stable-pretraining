"""CAPI: Cluster and Predict Latent Patches for Improved Masked Image Modeling.

Darcet et al., 2025. https://arxiv.org/abs/2502.08769

Example::

    import stable_pretraining as spt

    model = spt.methods.CAPI()  # installs its CAPIEMA callback automatically
    spt.Manager(trainer=trainer, module=model, data=data)()
"""

from .callbacks import CAPIEMA
from .forward import capi
from .loss import CAPILoss
from .method import CAPI, CAPIOutput

from .method import _schedule  # noqa: F401  (legacy private path)

__all__ = ["CAPI", "CAPIEMA", "CAPILoss", "CAPIOutput", "capi"]
