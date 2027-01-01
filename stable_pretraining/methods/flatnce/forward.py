"""FlatNCE forward function."""

from typing import Any

import torch

from stable_pretraining.methods._common import _embed_views, _get_views_list

__all__ = ["flatnce"]


def flatnce(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Learn two-view representations using the FlatNCE objective.

    Args:
        self: Module with ``backbone``, ``projector``, and ``flatnce_loss``
            attributes, normally a :class:`~stable_pretraining.losses.FlatNCELoss`.
        batch: Two view dicts under ``views`` (a list or named dict), or a
            single ``image`` dict for evaluation. Views may include ``label``.
        stage: Logging stage, e.g. ``fit``, ``validate``, or ``test``.

    Returns:
        Dict with backbone ``embedding``, optional ``label``, and a scalar
        ``loss`` for two-view training. Embeddings and labels are concatenated
        in view order.

    Note:
        Introduced in :cite:`chen2021flatnce`. Uses SimCLR's encoder/projector
        and callback contract. The loss is numerically one even while
        gradients train the model; use probes to measure representation
        quality. Single-view evaluation skips the loss.
    """
    out = {}
    views = _get_views_list(batch)
    if views is not None:
        if isinstance(views, dict):
            views = list(views.values())
        if len(views) != 2:
            raise ValueError(
                f"FlatNCE requires exactly 2 views, got {len(views)}. "
                "For other configurations, please implement a custom forward function."
            )

        embeddings = _embed_views(self.backbone, [view["image"] for view in views])
        out["embedding"] = torch.cat(embeddings, dim=0)

        if "label" in views[0]:
            out["label"] = torch.cat([view["label"] for view in views], dim=0)

        if self.training:
            projections = [self.projector(emb) for emb in embeddings]
            out["loss"] = self.flatnce_loss(projections[0], projections[1])
            self.log(
                f"{stage}/loss",
                out["loss"],
                on_step=True,
                on_epoch=True,
                sync_dist=True,
            )
    else:
        out["embedding"] = self.backbone(batch["image"])
        if "label" in batch:
            out["label"] = batch["label"]

    return out
