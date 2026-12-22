"""Model setup and counterfactual scoring for MIMIC-III."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import lightning as pl
import torch

import stable_pretraining as spt
from stable_pretraining.methods.costar.forward import _costar_ssl

from .common import evaluation, move, require
from .components import OutcomeModel, loss_statistics, weighted_loss
from .data import iter_mimic_counterfactual_chunks, load_mimic_counterfactual_base

INPUT_KEYS = ("dynamic_history", "static_features", "valid_mask")
SSL_METHOD = "spt.COSTAR"
TRAINING_BACKEND = "spt.Manager"
SUPERVISED_CHECKPOINT_POLICY = "best_validation"
ARMS = ("random", "ssl")
STAGES = ("source", "target")
HORIZONS = 11
REPORT_HORIZONS = 6
SSL_BATCH_SIZE = 64
SUPERVISED_BATCH_SIZE = 32
HISTORY_BATCH_SIZE = 128
COUNTERFACTUAL_CHUNK_SIZE = 1024
SSL_MAX_EPOCHS = 50
SUPERVISED_MAX_EPOCHS = 100

LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0

CONFIG = {
    "covariate_dim": 25,
    "treatment_dim": 3,
    "outcome_dim": 2,
    "static_dim": 44,
    "d_model": 36,
    "num_heads": 3,
    "num_layers": 1,
    "max_relative_distance": 15,
    "ffn_hidden_dim": 144,
    "predictor_hidden_dim": 72,
    "dropout": 0.1,
    "temperature": 1.0,
    "momentum": 0.99,
    "scale_std": 0.5,
    "shift_std": 0.5,
    "jitter_std": 0.5,
    "augmentation_probability": 0.5,
}


def _counterfactual_metrics(sums: torch.Tensor, counts: torch.Tensor) -> dict[str, Any]:
    """Compute the per-horizon and reported RMSE values from squared errors.

    Args:
        sums: Squared-error totals with shape [11, 2], one column per outcome.
        counts: Valid prediction-origin counts for each of the 11 horizons.

    Returns:
        Metric values and error totals, including mean RMSE over horizons 1–6.
        Outcome errors are summed without dividing by the number of outcomes.
    """
    require(
        sums.shape == (HORIZONS, 2) and counts.shape == (HORIZONS,),
        "Metric schema changed.",
    )
    require(
        bool(torch.isfinite(sums).all())
        and bool((sums >= 0).all())
        and bool((counts > 0).all()),
        "Invalid error totals.",
    )
    rmse = (sums.double().sum(-1) / counts.double()).sqrt()
    return {
        "mean_rmse6": float(rmse[:REPORT_HORIZONS].mean()),
        "rmse_per_horizon": rmse.tolist(),
        "squared_error_sum_per_horizon_and_outcome": sums.tolist(),
        "target_count_per_horizon": counts.tolist(),
    }


def base_model() -> spt.COSTAR:
    """Construct the repository's COSTAR model using the benchmark configuration.

    Returns:
        A newly initialized COSTAR model.
    """
    model = spt.COSTAR(**CONFIG)
    model.optim = {
        "optimizer": {
            "type": "Adam",
            "lr": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
        },
        "scheduler": {"type": "ConstantLR", "factor": 1.0},
    }
    return model


class SSLValidationLoss(pl.Callback):
    """Measure the native COSTAR contrastive objective on held-out histories."""

    def on_validation_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,
        batch: dict[str, torch.Tensor],
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        # COSTAR's validation stage emits clean embeddings, so evaluate the
        # contrastive objective on two augmented views directly (no logging,
        # no EMA update).
        history, mask = batch["dynamic_history"], batch["valid_mask"]
        loss = _costar_ssl(
            pl_module,
            pl_module.augmentation(history, mask),
            pl_module.augmentation(history, mask),
            batch["static_features"],
            mask,
        )["loss"]
        pl_module.log(
            "val/loss",
            loss,
            on_step=False,
            on_epoch=True,
            batch_size=len(batch["valid_mask"]),
        )


def outcome_model(
    encoder_state: dict[str, torch.Tensor] | None = None,
    head_state: dict[str, torch.Tensor] | None = None,
) -> OutcomeModel:
    """Build an outcome model from an encoder and optional prediction head.

    Args:
        encoder_state: Optional complete encoder state, loaded strictly.
        head_state: Optional complete head state; otherwise initialize a head.

    Returns:
        An outcome model with the benchmark pooling and additive decoder.
    """
    base = base_model()
    if encoder_state is not None:
        base.encoder.load_state_dict(encoder_state, strict=True)
    model = OutcomeModel(
        base.encoder,
        base.pooling,
        d_model=CONFIG["d_model"],
        treatment_dim=CONFIG["treatment_dim"],
        outcome_dim=CONFIG["outcome_dim"],
        max_horizon=HORIZONS,
        hidden_dim=128,
    )
    if head_state is not None:
        model.head.load_state_dict(head_state, strict=True)
    return model


def _supervised_forward(
    self: spt.Module, batch: dict[str, torch.Tensor], stage: str
) -> dict[str, torch.Tensor]:
    prediction = self.outcome_model(batch)
    loss = weighted_loss(prediction, batch["target"], batch["target_mask"])
    if stage in ("fit", "validate"):
        self.log(
            "train/loss" if stage == "fit" else "val/loss",
            loss,
            on_step=False,
            on_epoch=True,
            batch_size=len(batch["valid_mask"]),
        )
    return {"loss": loss}


def supervised_module(
    model: OutcomeModel, *, lr: float = 0.001, weight_decay: float = 0.0
) -> spt.Module:
    """Wrap a factual outcome model for supervised training and validation.

    Args:
        model: Outcome model to train in place.
        lr: Constant Adam learning rate.
        weight_decay: Adam weight decay.

    Returns:
        Training module that registers the outcome model and logs
        patient-weighted training and validation losses per epoch.
    """
    return spt.Module(
        forward=_supervised_forward,
        outcome_model=model,
        hparams={},
        optim={
            "optimizer": {
                "type": "Adam",
                "lr": lr,
                "weight_decay": weight_decay,
                "exclude_bias_norm": False,
            },
            "scheduler": {"type": "ConstantLR", "factor": 1.0},
        },
    )


def restore(path: Path, device: str) -> OutcomeModel:
    """Restore an outcome model for counterfactual inference.

    Args:
        path: Path to the saved outcome-model checkpoint.
        device: Device on which to place the restored model.

    Returns:
        An evaluation-mode outcome model with its full encoder and head state.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = outcome_model()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.to(device).eval()


def counterfactual(model: OutcomeModel, device: str, seed: int) -> dict[str, Any]:
    """Evaluate counterfactual outcomes with separate mode-specific caches.

    Args:
        model: Trained outcome model already on the requested device.
        device: Device used for history encoding and outcome prediction.
        seed: Published cohort seed resolved through the configured catalog.

    Returns:
        Test RMSE and SSE/counts, using one-step cases for horizon 1 and
        sequential cases for horizons 2–11.
    """
    sums = torch.zeros(HORIZONS, 2, dtype=torch.float64)
    counts = torch.zeros(HORIZONS, dtype=torch.long)
    with evaluation(model):
        for mode in ("one_step", "sequential"):
            base = load_mimic_counterfactual_base(seed=seed, mode=mode)
            histories, masks = [], []
            for start in range(0, len(base["dynamic_history"]), HISTORY_BATCH_SIZE):
                batch = move(
                    {
                        key: value[start : start + HISTORY_BATCH_SIZE]
                        for key, value in base.items()
                        if key in INPUT_KEYS
                    },
                    device,
                )
                histories.append(model.encode_history(batch).cpu())
                masks.append(batch["valid_mask"].cpu())
            cached, valid = torch.cat(histories), torch.cat(masks)
            for chunk in iter_mimic_counterfactual_chunks(
                seed=seed, mode=mode, chunk_size=COUNTERFACTUAL_CHUNK_SIZE
            ):
                patients, origins = (
                    chunk["patient_index"].long(),
                    chunk["origin_index"].long(),
                )
                require(
                    bool(valid[patients, origins].all()),
                    "Invalid counterfactual origin.",
                )
                history = cached[patients, origins].unsqueeze(1).to(device)
                plans = chunk["future_treatments"].unsqueeze(1).to(device)
                target = chunk["target_standardized"].unsqueeze(1).to(device)
                mask = chunk["target_mask"].unsqueeze(1).to(device)
                prediction = model.predict_from_history(history, plans, mask)
                errors, available = loss_statistics(prediction, target, mask)
                chosen = slice(0, 1) if mode == "one_step" else slice(1, None)
                sums[chosen] += errors[chosen]
                counts[chosen] += available[chosen]
    return _counterfactual_metrics(sums, counts)
