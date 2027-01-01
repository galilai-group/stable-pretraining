"""DIET forward function."""

from typing import Any

import torch

__all__ = ["diet"]


def _diet_index_loss(
    self, embedding: torch.Tensor, sample_idx: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return DIET's ``(logits, loss)`` for embeddings and their dataset indices."""
    if sample_idx.ndim != 1 or sample_idx.shape[0] != embedding.shape[0]:
        raise ValueError("sample_idx must have shape [batch_size]")
    targets = sample_idx.to(device=embedding.device, dtype=torch.long)
    if torch.any((targets < 0) | (targets >= self.num_samples)):
        raise ValueError("sample_idx values must be in [0, num_samples)")
    logits = self.index_classifier(embedding)
    loss = torch.nn.functional.cross_entropy(
        logits, targets, label_smoothing=self.label_smoothing
    )
    return logits, loss


def diet(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for DIET (Datum Index as Target).

    DIET trains a backbone without a projector by classifying each training
    image into its own class, its stable dataset index, with a bias-free
    linear classifier and a label-smoothed cross-entropy. Semantic labels are
    passed through only for downstream evaluation callbacks.

    Args:
        self: Module instance (automatically bound) with required attributes:
            - backbone: Feature extraction network
            - index_classifier: Bias-free ``nn.Linear(embed_dim, num_samples)``
            - num_samples: Number of training examples (index classes)
            - label_smoothing: Cross-entropy label smoothing (0.8 in the paper)
        batch: Single-view dict with ``image`` and, during training, the stable
            dataset index ``sample_idx`` (added by ``spt.data`` datasets)
        stage: Lightning stage ('fit', 'validate', 'test' or 'predict')

    Returns:
        Dictionary containing:
            - 'embedding': Feature representations from the backbone
            - 'loss': Index-classification loss (zero outside training)
            - 'logits': Index logits (``None`` outside training)
            - 'label': Labels if present (for probes/callbacks)

    Note:
        Introduced in :cite:`balestriero2023unsupervised`. Every training
        example is its own class, so ``index_classifier`` has
        ``embed_dim * num_samples`` parameters.

    Example:
        ::

            import torch
            import stable_pretraining as spt
            from stable_pretraining.forward import diet

            backbone = spt.backbone.from_timm("resnet18", num_classes=0)
            module = spt.Module(
                forward=diet,
                backbone=backbone,
                index_classifier=torch.nn.Linear(512, 50_000, bias=False),
                num_samples=50_000,
                label_smoothing=0.8,
                optim={"optimizer": {"type": "AdamW", "lr": 1e-3}},
            )
    """
    embedding = self.backbone(batch["image"])
    logits = None
    if self.training and stage not in {"validate", "test", "predict"}:
        sample_idx = batch.get("sample_idx")
        if sample_idx is None:
            raise ValueError("DIET training requires stable sample_idx targets")
        logits, loss = _diet_index_loss(self, embedding, sample_idx)
        if getattr(self, "_trainer", None) is not None:
            self.log(
                f"{stage}/loss",
                loss,
                on_step=True,
                on_epoch=True,
                sync_dist=True,
            )
    else:
        loss = embedding.new_zeros(())

    return {
        "loss": loss,
        "embedding": embedding,
        "logits": logits,
        "label": batch.get("label"),
    }
