"""RC-aux: reachability-calibrated auxiliary objective for latent world models.

Multi-horizon open-loop latent prediction plus a budget-conditioned
reachability classifier with temporal hard negatives and cross-trajectory
negatives; predicted latents enter the reachability branch with stop-gradient.

References:
    Li, Li, Maeda, Ogawa, Haseyama. "Predictive but Not Plannable: RC-aux for
    Latent World Models." NeurIPS 2026.
    https://arxiv.org/abs/2605.07278
"""

from typing import Optional, Sequence

import torch.nn as nn

from stable_pretraining.methods._base import Method

from .forward import rcaux
from .loss import RCauxLoss
from .meta import META

__all__ = ["RCaux"]


def _trajectory_batch(*args, **kwargs) -> dict:
    """RCaux has no tensor form: its world model reads a trajectory batch dict."""
    raise TypeError("RCaux expects a trajectory batch dict.")


class RCaux(Method):
    """Train an action-conditioned world model with the RC-aux objective :cite:`li2026rcaux`.

    Unlike image SSL methods there is no timm encoder: the world model owns
    encoding and action-conditioned rollout, so it is supplied as a module.

    :param world_model: Module taking the trajectory batch dict and returning a
        dict with ``embedding`` ``(B, T, D)`` and, in training mode,
        ``prediction`` ``(B, K, D)``; optionally a scalar ``regularization_loss``.
    :param embedding_dim: Latent dimension ``D``.
    :param max_horizon: Largest reachability budget ``H_max`` (default 5).
    :param context_index: Index in ``embedding`` of the target of the first
        prediction (default ``T - K``).
    :param hidden_dim: Width of the reachability head (default 512).
    :param horizon_dim: Size of the budget embedding (default 32).
    :param prediction_weight: Weight of the multi-horizon prediction loss.
    :param reachability_weight: Weight ``beta`` of the reachability loss (0.35).
    :param predicted_pair_weight: Weight ``rho_pred`` of predicted-source pairs (0.5).
    :param temporal_negative_weight: Weight of too-short-budget negatives.
    :param batch_negative_weight: Weight of cross-trajectory negatives.
    :param regularization_weight: Weight ``alpha`` of the world model's
        ``regularization_loss`` (default 0.0: ignored unless set).
    :param horizon_weights: Optional per-horizon prediction weights ``w_k``.

    Note:
        Cross-trajectory negatives come from the local batch on each DDP rank;
        there is no latent all-gather. A local batch of one has none.
        The default optimizer is AdamW (lr 3e-4); override with
        ``model.optim = {...}``.

    Example:
        ::

            model = RCaux(world_model, embedding_dim=256, max_horizon=5)
            spt.Manager(trainer=trainer, module=model, data=data)()
    """

    forward_fn = rcaux
    meta = META
    inputs = _trajectory_batch

    def __init__(
        self,
        world_model: nn.Module,
        embedding_dim: int,
        max_horizon: int = 5,
        context_index: Optional[int] = None,
        hidden_dim: int = 512,
        horizon_dim: int = 32,
        prediction_weight: float = 1.0,
        reachability_weight: float = 0.35,
        predicted_pair_weight: float = 0.5,
        temporal_negative_weight: float = 1.0,
        batch_negative_weight: float = 1.0,
        regularization_weight: float = 0.0,
        horizon_weights: Optional[Sequence[float]] = None,
    ):
        super().__init__()
        self.world_model = world_model
        self.context_index = context_index
        self.rcaux_loss = RCauxLoss(
            embedding_dim=embedding_dim,
            max_horizon=max_horizon,
            hidden_dim=hidden_dim,
            horizon_dim=horizon_dim,
            prediction_weight=prediction_weight,
            reachability_weight=reachability_weight,
            predicted_pair_weight=predicted_pair_weight,
            temporal_negative_weight=temporal_negative_weight,
            batch_negative_weight=batch_negative_weight,
            regularization_weight=regularization_weight,
            horizon_weights=horizon_weights,
        )
        self.optim = {"optimizer": {"type": "AdamW", "lr": 3e-4}}
