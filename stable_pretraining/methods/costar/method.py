"""COSTAR self-supervised pretraining for longitudinal histories."""

from __future__ import annotations

from copy import deepcopy
import math
from typing import Optional

import torch

from stable_pretraining.backbone.mlp import MLP
from stable_pretraining.backbone.utils import TeacherStudentWrapper
from stable_pretraining.methods._base import Method, MethodOutput, trains_when

from .forward import costar
from .loss import COSTARLoss
from .meta import META
from .modules import (
    COSTARAugmentation,
    COSTAREncoder,
    COSTARPooling,
    _feature_counts,
    select_last_valid_representations,
)

__all__ = ["COSTAR", "COSTAROutput"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
COSTAROutput = MethodOutput


@trains_when(lambda view1, view2=None, **kwargs: view2 is not None)
def _history_views(
    view1: torch.Tensor,
    view2: Optional[torch.Tensor] = None,
    *,
    static_features: Optional[torch.Tensor] = None,
    valid_mask: Optional[torch.Tensor] = None,
) -> dict:
    """Pack COSTAR's tensor inputs into the batch :func:`costar` expects.

    ``view1``/``view2`` are two augmentations [B, T, X+A+Y] of the same
    histories (e.g. from ``model.augmentation``); they become the batch's
    ``views`` pair, which bypasses the internal augmentation. With
    ``view2=None``, ``view1`` is the (clean) ``dynamic_history``.
    """
    if static_features is None:
        raise ValueError("static_features is required with history tensors.")
    batch = {"dynamic_history": view1, "static_features": static_features}
    if valid_mask is not None:
        batch["valid_mask"] = valid_mask
    if view2 is not None:
        if view2.shape != view1.shape:
            raise ValueError("view1 and view2 must have the same shape.")
        batch["views"] = (view1, view2)
    return batch


class COSTAR(Method):
    """COSTAR: self-supervised pretraining for longitudinal histories :cite:`meng2023costar`.

    Online encoder (alternating causal temporal / feature-wise attention),
    shared MLP prediction head and EMA teacher, trained on all valid history
    prefixes with ``L = L_H + (L_X + L_A + L_Y) / 3`` (Eqs. 2-6). Defaults
    follow the paper's semi-synthetic MIMIC-III setting (Table 11): width 36,
    3 heads, 1 layer, dropout 0.1, temperature 1, momentum 0.99, Adam with a
    constant learning rate of 1e-3.

    :param covariate_dim: Number of time-varying covariates X (0 omits the
        covariate contrast).
    :param treatment_dim: Number of (previous) treatments A (> 0).
    :param outcome_dim: Number of observed outcomes Y (> 0).
    :param static_dim: Number of static features V (>= 0).
    :param d_model: Representation width D (default 36).
    :param num_heads: Attention heads; must divide ``d_model`` (default 3).
    :param num_layers: Temporal/feature block pairs (default 1).
    :param max_relative_distance: Relative-position clipping radius (default 15).
    :param ffn_hidden_dim: FFN width (default ``4 * d_model``).
    :param predictor_hidden_dim: Prediction-head width (default ``2 * d_model``).
    :param dropout: Encoder and pooling dropout (default 0.1).
    :param temperature: InfoNCE temperature (default 1.0).
    :param momentum: Constant EMA decay of the teacher, in [0, 1) (default 0.99).
    :param scale_std: Std of the batch-shared multiplicative noise (default 0.5).
    :param shift_std: Std of the batch-shared additive offset (default 0.5).
    :param jitter_std: Std of the pointwise noise (default 0.5).
    :param augmentation_probability: Probability of applying each augmentation
        (default 0.5).

    Note:
        The EMA teacher is a :class:`~stable_pretraining.backbone.TeacherStudentWrapper`
        updated once per optimizer step by
        :class:`~stable_pretraining.callbacks.TeacherStudentCallback`, which
        :class:`~stable_pretraining.Manager` adds automatically. InfoNCE
        negatives are process-local under DDP.

    Example:
        ::

            model = COSTAR(
                covariate_dim=25, treatment_dim=3, outcome_dim=2, static_dim=44
            )
            spt.Manager(trainer=trainer, module=model, data=data)()

            # Tensor call: two augmented histories -> MethodOutput with the
            # loss (train mode); one history -> clean endpoint embedding with
            # a zero loss (eval mode). In train mode a single history is
            # augmented twice internally, as in a training step.
            out = model(view1, view2, static_features=static, valid_mask=mask)
    """

    forward_fn = costar
    meta = META
    inputs = _history_views

    def __init__(
        self,
        covariate_dim: int,
        treatment_dim: int,
        outcome_dim: int,
        static_dim: int,
        d_model: int = 36,
        num_heads: int = 3,
        num_layers: int = 1,
        max_relative_distance: int = 15,
        ffn_hidden_dim: Optional[int] = None,
        predictor_hidden_dim: Optional[int] = None,
        dropout: float = 0.1,
        temperature: float = 1.0,
        momentum: float = 0.99,
        scale_std: float = 0.5,
        shift_std: float = 0.5,
        jitter_std: float = 0.5,
        augmentation_probability: float = 0.5,
    ) -> None:
        super().__init__()
        if not math.isfinite(momentum) or not 0 <= momentum < 1:
            raise ValueError("momentum must be finite and in [0,1).")
        dimensions = (covariate_dim, treatment_dim, outcome_dim)
        self.backbone = TeacherStudentWrapper(
            COSTAREncoder(
                *dimensions,
                static_dim,
                d_model,
                num_heads,
                num_layers,
                max_relative_distance,
                ffn_hidden_dim,
                dropout,
            ),
            warm_init=True,
            base_ema_coefficient=momentum,
            final_ema_coefficient=momentum,
        )
        self.pooling = COSTARPooling(
            *dimensions,
            dropout,
            allow_missing_covariates=covariate_dim == 0,
        )
        self.momentum_pooling = deepcopy(self.pooling)
        hidden = 2 * d_model if predictor_hidden_dim is None else predictor_hidden_dim
        _feature_counts(hidden)
        if hidden < 1:
            raise ValueError("Predictor hidden width must be positive.")
        self.predictor = MLP(d_model, [hidden, d_model], norm_layer=None, dropout=0.0)
        self.augmentation = COSTARAugmentation(
            *dimensions,
            scale_std,
            shift_std,
            jitter_std,
            probability=augmentation_probability,
            allow_missing_covariates=covariate_dim == 0,
        )
        self.costar_loss = COSTARLoss(temperature=temperature)
        self.embed_dim = d_model
        # Paper recipe: Adam, constant lr 1e-3 (reassign ``model.optim`` to change).
        self.optim = {
            "optimizer": {"type": "Adam", "lr": 1e-3},
            "scheduler": {"type": "ConstantLR", "factor": 1.0},
        }

    @property
    def encoder(self) -> "COSTAREncoder":
        """Online encoder used for representation extraction and fine-tuning."""
        return self.backbone.student

    @property
    def momentum_encoder(self) -> "COSTAREncoder":
        """EMA teacher encoder (no gradients)."""
        return self.backbone.teacher

    def encode(
        self,
        dynamic_history: torch.Tensor,
        static_features: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """Extract online endpoint representations with gradients.

        Args:
            dynamic_history: Floating [B,T,X+A+Y], already using A_prev.
            static_features: Floating [B,V].
            valid_mask: Optional boolean prefix mask [B,T].

        Returns:
            Available component and global representations [B,D].
        """
        tokens, _ = self.backbone.forward_student(
            dynamic_history, static_features, valid_mask
        )
        return select_last_valid_representations(
            self.pooling(tokens, valid_mask), valid_mask
        )
