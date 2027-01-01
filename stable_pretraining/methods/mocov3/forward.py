"""MoCo v3 forward function."""

from typing import Any

import torch
import torch.nn.functional as F

from stable_pretraining.methods._common import _get_views_list
from stable_pretraining.utils import all_gather

__all__ = ["mocov3"]


def _info_nce(p: torch.Tensor, t: torch.Tensor, temperature: float) -> torch.Tensor:
    """Symmetric InfoNCE — one direction; call twice and average for symmetry."""
    p = F.normalize(p, dim=-1)
    t = F.normalize(t, dim=-1)
    # gather targets across DDP for negatives
    t_all = torch.cat(all_gather(t), dim=0)
    logits = p @ t_all.T / temperature
    # positive index for each row is its own row offset by rank * batch
    rank = 0
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        rank = torch.distributed.get_rank()
    B = p.shape[0]
    targets = torch.arange(B, device=p.device) + rank * B
    return F.cross_entropy(logits, targets)


def mocov3(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for MoCo v3 (momentum contrast without a queue).

    Both views go through the online encoder, projector and predictor, and
    through the momentum encoder and projector. Each view's prediction is
    contrasted (InfoNCE, negatives gathered across ranks) against the momentum
    projections of the other view; the two directions are averaged.

    Args:
        self: Module instance (automatically bound) with required attributes:
            - backbone: ``TeacherStudentWrapper`` around the encoder
            - projector: ``TeacherStudentWrapper`` around the projection head
            - predictor: Prediction head on the online side
            - temperature: InfoNCE temperature
        batch: Two views (``{"views": [...]}`` or a dict of named views) for
            training, or a single ``{"image": ...}`` for evaluation. Labels
            are optional.
        stage: Training stage (``"fit"``/``"train"`` trains; anything else
            only embeds).

    Returns:
        Dictionary containing:
            - 'embedding': Momentum-encoder features, detached (both views
              concatenated, or of ``image``)
            - 'loss': Symmetric InfoNCE loss (training only)
            - 'prediction': Online predictions of both views (training only)
            - 'target': Momentum projections of both views (training only)
            - 'label': Labels if present (concatenated over views)

    Note:
        Introduced in :cite:`chen2021empirical`. Use
        :class:`~stable_pretraining.callbacks.TeacherStudentCallback` to update
        the momentum encoder.
    """
    out = {}

    views = _get_views_list(batch)
    if views is None:
        with torch.no_grad():
            emb = self.backbone.forward_teacher(batch["image"])
        out["embedding"] = emb.detach()
        if "label" in batch:
            out["label"] = batch["label"]
        return out

    if len(views) != 2:
        raise ValueError(
            f"MoCo v3 requires exactly 2 views, got {len(views)}. "
            "For other configurations, please implement a custom forward function."
        )
    view1 = views[0]["image"]
    view2 = views[1]["image"]
    if "label" in views[0]:
        out["label"] = torch.cat([view["label"] for view in views], dim=0)

    if not (self.training and stage in ("fit", "train")):
        with torch.no_grad():
            t1 = self.backbone.forward_teacher(view1)
            t2 = self.backbone.forward_teacher(view2)
        out["embedding"] = torch.cat([t1, t2], dim=0).detach()
        return out

    # Student path (gradients)
    s1 = self.backbone.forward_student(view1)
    s2 = self.backbone.forward_student(view2)
    zp1 = self.projector.forward_student(s1)
    zp2 = self.projector.forward_student(s2)
    p1 = self.predictor(zp1)
    p2 = self.predictor(zp2)

    # Teacher (no grad)
    with torch.no_grad():
        t1 = self.backbone.forward_teacher(view1)
        t2 = self.backbone.forward_teacher(view2)
        zt1 = self.projector.forward_teacher(t1)
        zt2 = self.projector.forward_teacher(t2)

    loss = (
        _info_nce(p1, zt2, self.temperature) + _info_nce(p2, zt1, self.temperature)
    ) / 2

    out["loss"] = loss
    out["embedding"] = torch.cat([t1, t2], dim=0).detach()
    out["prediction"] = torch.cat([p1, p2], dim=0)
    out["target"] = torch.cat([zt1, zt2], dim=0).detach()
    self.log(
        f"{stage}/loss",
        loss,
        on_step=True,
        on_epoch=True,
        sync_dist=True,
    )
    return out
