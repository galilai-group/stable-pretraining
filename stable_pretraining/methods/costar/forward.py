"""COSTAR forward function."""

from typing import Any

import torch

from .modules import select_last_valid_representations

__all__ = ["costar"]


def _costar_encode(
    encoder: torch.nn.Module,
    pooling: torch.nn.Module,
    history: torch.Tensor,
    static: torch.Tensor,
    mask: torch.Tensor | None,
    endpoints: bool = False,
) -> dict[str, torch.Tensor]:
    """Select endpoints or batch/time-ordered valid prefix representations."""
    tokens, _ = encoder(history, static, mask)
    representations = pooling(tokens, mask)
    if endpoints:
        return select_last_valid_representations(representations, mask)
    # Boolean indexing visits batch then time, identically for every view/stream.
    return {
        name: value.flatten(0, 1) if mask is None else value[mask]
        for name, value in representations.items()
    }


def _costar_ssl(
    self,
    first_view: torch.Tensor,
    second_view: torch.Tensor,
    static: torch.Tensor,
    mask: torch.Tensor | None,
) -> dict[str, torch.Tensor]:
    """COSTAR objective on two augmented histories sharing static inputs and mask.

    Used by :func:`costar` (and so by :class:`~stable_pretraining.methods.COSTAR`).
    Does not log and never updates the EMA teacher.
    """
    online_first = _costar_encode(self.encoder, self.pooling, first_view, static, mask)
    online_second = _costar_encode(
        self.encoder, self.pooling, second_view, static, mask
    )
    predictions_first = {
        name: self.predictor(value) for name, value in online_first.items()
    }
    predictions_second = {
        name: self.predictor(value) for name, value in online_second.items()
    }
    with torch.no_grad():
        target_pooling = getattr(self, "momentum_pooling", self.pooling)
        targets_first = _costar_encode(
            self.momentum_encoder, target_pooling, first_view, static, mask
        )
        targets_second = _costar_encode(
            self.momentum_encoder, target_pooling, second_view, static, mask
        )
    losses = self.costar_loss(
        predictions_first, predictions_second, targets_first, targets_second
    )
    lengths = (
        torch.full(
            (first_view.shape[0],),
            first_view.shape[1],
            dtype=torch.long,
            device=first_view.device,
        )
        if mask is None
        else mask.sum(dim=1, dtype=torch.long)
    )
    # Cumulative valid counts locate endpoints without re-encoding.
    embedding = online_first["history"][lengths.cumsum(dim=0) - 1]
    return {
        **losses,
        "embedding": embedding,
        "prediction": torch.cat(
            [predictions_first["history"], predictions_second["history"]]
        ),
        "target": torch.cat([targets_first["history"], targets_second["history"]]),
    }


def costar(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for COSTAR (Meng et al., 2023) on longitudinal histories.

    COSTAR contrasts two augmented views of every valid history prefix with a
    MoCo v3-style online encoder, shared prediction head and EMA target encoder:
    ``L = L_H + mean(L_X, L_A, L_Y)``, each term summing both cross-view
    InfoNCE directions (Eqs. 2-6).

    Args:
        self: Module with ``encoder``, ``momentum_encoder``, ``pooling``,
            ``predictor``, ``augmentation`` and ``costar_loss`` (e.g.
            :class:`~stable_pretraining.methods.COSTAR`).
        batch: ``dynamic_history`` [B, T, X+A+Y] (treatments already shifted),
            ``static_features`` [B, V] and optional boolean right-padded
            ``valid_mask`` [B, T]. An optional ``views`` pair of augmented
            histories bypasses the internal augmentation.
        stage: ``"fit"``/``"train"`` computes the SSL loss; ``"validate"``,
            ``"val"``, ``"test"`` and ``"predict"`` return clean online
            endpoint embeddings with a zero loss.

    Returns:
        Dictionary with ``embedding`` [B, D] (online history endpoint) and
        ``loss``. Training adds ``loss_history``, the component losses,
        ``prediction`` [2N, D] and detached ``target`` [2N, D], where N is the
        number of valid prefixes. Evaluation adds ``embedding_<stream>``.

    Note:
        Negatives are all other valid prefixes of the local batch (including
        other times of the same sequence), as in the official implementation;
        under DDP they stay rank-local. The EMA teacher is updated by
        :class:`~stable_pretraining.callbacks.TeacherStudentCallback`, never here.
    """
    if not isinstance(batch, dict):
        raise TypeError("COSTAR batches must be dictionaries.")
    if stage not in ("fit", "train", "validate", "val", "test", "predict"):
        raise ValueError("Unsupported COSTAR stage.")
    history = batch["dynamic_history"]
    static = batch["static_features"]
    mask = batch.get("valid_mask")
    if stage not in ("fit", "train"):
        representations = _costar_encode(
            self.encoder, self.pooling, history, static, mask, endpoints=True
        )
        return {
            "embedding": representations["history"],
            "loss": representations["history"].new_zeros(()),
            **{f"embedding_{name}": value for name, value in representations.items()},
        }

    if "views" in batch:
        views = batch["views"]
        if not isinstance(views, (tuple, list)) or len(views) != 2:
            raise ValueError("views must be a pair of augmented history tensors.")
        if any(
            not isinstance(view, torch.Tensor) or view.shape != history.shape
            for view in views
        ):
            raise ValueError("Each augmented view must match dynamic_history's shape.")
        first_view, second_view = views
    else:
        first_view = self.augmentation(history, mask)
        second_view = self.augmentation(history, mask)

    out = _costar_ssl(self, first_view, second_view, static, mask)
    if getattr(self, "_trainer", None) is not None:
        batch_size = out["prediction"].shape[0] // 2
        self.log(
            f"{stage}/loss",
            out["loss"],
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            prog_bar=True,
            batch_size=batch_size,
        )
        self.log_dict(
            {
                f"{stage}/{name}": value
                for name, value in out.items()
                if name.startswith("loss_")
            },
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            batch_size=batch_size,
        )
    return out
