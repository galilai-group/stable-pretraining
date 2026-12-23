"""RC-aux: reachability-calibrated auxiliary objective for latent world models.

Li, Li, Maeda, Ogawa & Haseyama, NeurIPS 2026. https://arxiv.org/abs/2605.07278

Example::

    import stable_pretraining as spt

    # world_model maps a trajectory batch dict to {"embedding", "prediction"}
    model = spt.methods.RCaux(world_model, embedding_dim=256, max_horizon=5)
"""

from .forward import rcaux
from .loss import BudgetConditionedReachabilityHead, RCauxLoss
from .method import RCaux

__all__ = ["BudgetConditionedReachabilityHead", "RCaux", "RCauxLoss", "rcaux"]
