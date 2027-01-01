"""Outcome prediction and masked losses for the MIMIC-III benchmark."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F


class OutcomeHead(nn.Module):
    """Add history, instantaneous treatment and causal preceding-plan codes."""

    def __init__(
        self,
        d_model: int = 36,
        treatment_dim: int = 3,
        outcome_dim: int = 2,
        max_horizon: int = 11,
        hidden_dim: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if min(d_model, treatment_dim, outcome_dim, max_horizon, hidden_dim) < 1:
            raise ValueError("Outcome dimensions must be positive.")
        if dropout != 0:
            raise ValueError("The released outcome MLP has no extra dropout.")
        self.d_model, self.max_horizon = d_model, max_horizon
        self.treatment_dim, self.outcome_dim = treatment_dim, outcome_dim
        self.instantaneous_treatment = nn.Linear(treatment_dim, d_model)
        self.preceding_treatments = nn.Conv1d(treatment_dim, d_model, max_horizon)
        self.predictor = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, outcome_dim),
        )

    def forward(
        self,
        history: torch.Tensor,
        future_treatments: torch.Tensor,
        target_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if history.ndim != 3 or future_treatments.ndim != 4:
            raise ValueError("Need history [B,T,D] and plans [B,T,H,A].")
        batch, times, horizons, treatments = future_treatments.shape
        if (
            history.shape != (batch, times, self.d_model)
            or treatments != self.treatment_dim
            or not 1 <= horizons <= self.max_horizon
        ):
            raise ValueError("Outcome history/plan dimensions disagree.")
        if target_mask is None:
            target_mask = torch.ones(
                (batch, times, horizons),
                dtype=torch.bool,
                device=history.device,
            )
        if target_mask.dtype != torch.bool or target_mask.shape != (
            batch,
            times,
            horizons,
        ):
            raise ValueError("Need boolean target_mask [B,T,H].")
        history = torch.where(target_mask.any(-1, keepdim=True), history, 0.0)
        plan = torch.where(target_mask[..., None], future_treatments, 0.0)
        # h=0 has no preceding planned treatment; h>0 excludes its current A.
        preceding = torch.cat((torch.zeros_like(plan[:, :, :1]), plan[:, :, :-1]), 2)
        preceding = preceding.reshape(batch * times, horizons, treatments).transpose(
            1, 2
        )
        prefix = self.preceding_treatments(F.pad(preceding, (self.max_horizon - 1, 0)))
        prefix = prefix.transpose(1, 2).reshape(batch, times, horizons, self.d_model)
        current = self.instantaneous_treatment(plan)
        prediction = self.predictor(history[:, :, None] + prefix + current)
        return torch.where(target_mask[..., None], prediction, 0.0)


class OutcomeModel(nn.Module):
    """Attach the additive outcome head to COSTAR history representations."""

    def __init__(
        self,
        encoder: nn.Module,
        pooling: nn.Module,
        d_model: int = 36,
        treatment_dim: int = 3,
        outcome_dim: int = 2,
        max_horizon: int = 11,
        hidden_dim: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.encoder, self.pooling = encoder, pooling
        self.head = OutcomeHead(
            d_model,
            treatment_dim,
            outcome_dim,
            max_horizon,
            hidden_dim,
            dropout,
        )

    def encode_history(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Encode only observed history; return all causal origin codes."""
        mask = batch.get("valid_mask")
        tokens, _ = self.encoder(
            batch["dynamic_history"], batch["static_features"], mask
        )
        return self.pooling(tokens, mask)["history"]

    def predict_from_history(
        self,
        history: torch.Tensor,
        future_treatments: torch.Tensor,
        target_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if history.ndim == 2:
            return self.head(
                history[:, None],
                future_treatments[:, None],
                None if target_mask is None else target_mask[:, None],
            )[:, 0]
        return self.head(history, future_treatments, target_mask)

    def forward(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self.predict_from_history(
            self.encode_history(batch),
            batch["future_treatments"],
            batch.get("target_mask"),
        )


def _loss_inputs(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        prediction.ndim != 4
        or target.shape != prediction.shape
        or prediction.dtype != torch.float32
        or target.dtype != torch.float32
        or mask.dtype != torch.bool
        or mask.shape != prediction.shape[:-1]
        or target.device != prediction.device
        or mask.device != prediction.device
    ):
        raise ValueError(
            "Require float32 predictions/targets [B,T,H,Y], bool mask [B,T,H]."
        )
    if not bool(mask.any()):
        raise ValueError("A supervised batch needs at least one valid origin/horizon.")
    safe_prediction = torch.where(mask[..., None], prediction, 0.0)
    safe_target = torch.where(mask[..., None], target, 0.0)
    if not bool(
        torch.isfinite(safe_prediction).all() & torch.isfinite(safe_target).all()
    ):
        raise ValueError("Available predictions and targets must be finite.")
    return safe_prediction, safe_target


def mean_one_inverse_weights(horizons: int, device: torch.device | str) -> torch.Tensor:
    """Return released float32 inverse horizon weights with mean one."""
    weights = torch.arange(
        1, horizons + 1, dtype=torch.float32, device=device
    ).reciprocal()
    return weights * (horizons / weights.sum())


def weighted_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Actual float32 pooled loss summing outcomes per valid origin and horizon."""
    prediction, target = _loss_inputs(prediction, target, mask)
    with torch.autocast(device_type=prediction.device.type, enabled=False):
        weights = mean_one_inverse_weights(prediction.shape[2], prediction.device)
        squared = F.mse_loss(prediction, target, reduction="none")
        weighted = torch.einsum("bthy,h->bthy", squared, weights)
        numerator = (weighted * mask[..., None]).sum()
        count = mask.sum()
        return numerator / count


@torch.no_grad()
def loss_statistics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return diagnostic float64 SSE[H,Y] and int64 valid-origin counts[H]."""
    prediction, target = _loss_inputs(prediction, target, mask)
    errors = prediction.double() - target.double()
    return errors.square().sum((0, 1)).cpu(), mask.sum((0, 1)).cpu()
