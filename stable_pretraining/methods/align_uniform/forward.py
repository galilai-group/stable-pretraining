"""Alignment and Uniformity forward function."""

from typing import Any

import torch

from stable_pretraining.methods._common import _embed_views, _get_views_list

__all__ = ["align_uniform"]


def align_uniform(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for Alignment and Uniformity self-supervised learning.

    The two-view objective minimizes the distance between positive pairs and
    spreads all normalized projected embeddings over the unit hypersphere.

    Args:
        self: Module instance with ``backbone``, ``projector``, and
            ``align_uniform_loss`` attributes.
        batch: A two-view batch from ``MultiViewTransform`` or a single-view
            dictionary for evaluation.
        stage: Training stage (``"train"``, ``"val"``, or ``"test"``).

    Returns:
        A dictionary containing the backbone ``embedding`` and, during
        training, ``loss``, ``alignment``, and ``uniformity``. Labels are
        included when present in the input.

    Note:
        Introduced by Wang and Isola :cite:`wang2020understanding`.
        In distributed training, uniformity gathers both views across ranks;
        alignment is computed only between the paired local views.
    """
    out = {}
    views = _get_views_list(batch)
    if views is None:
        out["embedding"] = self.backbone(batch["image"])
        if "label" in batch:
            out["label"] = batch["label"]
        return out

    if len(views) != 2:
        raise ValueError(f"AlignUniform requires exactly 2 views, got {len(views)}")

    embeddings = _embed_views(self.backbone, [view["image"] for view in views])
    out["embedding"] = torch.cat(embeddings, dim=0)
    if "label" in views[0]:
        out["label"] = torch.cat([view["label"] for view in views], dim=0)

    if self.training:
        projections = [self.projector(embedding) for embedding in embeddings]
        loss, alignment, uniformity = self.align_uniform_loss.loss_and_terms(
            *projections
        )
        out["loss"] = loss
        out["alignment"] = alignment
        out["uniformity"] = uniformity
        self.log(
            f"{stage}/loss",
            loss,
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            f"{stage}/alignment",
            alignment,
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            f"{stage}/uniformity",
            uniformity,
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )

    return out
