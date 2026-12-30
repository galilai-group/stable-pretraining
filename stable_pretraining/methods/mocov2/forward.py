"""MoCo v2 forward function."""

from typing import Any

import torch
import torch.nn.functional as F

from stable_pretraining.methods._common import _get_views_list
from stable_pretraining.utils import all_gather

__all__ = ["mocov2"]


def mocov2(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for MoCo v2 (Momentum Contrast with a key queue).

    The online encoder embeds the first view into a query; the momentum
    encoder embeds the second view into its key. The query is contrasted
    (InfoNCE) against its key and the keys of earlier batches stored in a FIFO
    queue. The current keys (gathered from all ranks under DDP) are appended
    to the queue afterwards.

    Args:
        self: Module instance (automatically bound) with required attributes:
            - backbone: ``TeacherStudentWrapper`` around the encoder
            - projector: ``TeacherStudentWrapper`` around the projection head
            - queue: ``UnsortedQueue`` of past keys
            - temperature: InfoNCE temperature
        batch: Two views (``{"views": [...]}`` or a dict of named views) for
            training, or a single ``{"image": ...}`` for evaluation. Labels
            are optional.
        stage: Training stage (``"fit"``/``"train"`` trains; anything else
            only embeds).

    Returns:
        Dictionary containing:
            - 'embedding': Momentum-encoder features of the first view (or of
              ``image``), detached
            - 'loss': InfoNCE loss (training only)
            - 'queries', 'keys': L2-normalized query and key projections
              (training only)
            - 'label': Labels of the first view (or of ``image``) if present

    Note:
        Introduced in :cite:`chen2020improved`. Only ``views[0]`` is a query
        and only ``views[1]`` is a key (the loss is not symmetrized). Use
        :class:`~stable_pretraining.callbacks.TeacherStudentCallback` to
        update the momentum encoder. The queue is updated only in training.
        With an empty queue the loss is 0, as there are no negatives;
        :class:`~stable_pretraining.methods.MoCov2` fills it with random keys.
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
            f"MoCo v2 requires exactly 2 views, got {len(views)}. "
            "For other configurations, please implement a custom forward function."
        )
    view1 = views[0]["image"]
    view2 = views[1]["image"]
    if "label" in views[0]:
        out["label"] = views[0]["label"]

    if not (self.training and stage in ("fit", "train")):
        with torch.no_grad():
            out["embedding"] = self.backbone.forward_teacher(view1).detach()
        return out

    # Query (student) on view1
    q = self.projector.forward_student(self.backbone.forward_student(view1))
    q = F.normalize(q, dim=-1)

    # Key (teacher / momentum) on view2 — no grad
    with torch.no_grad():
        k = self.projector.forward_teacher(self.backbone.forward_teacher(view2))
        k = F.normalize(k, dim=-1)
        # Snapshot the queue so this batch's keys cannot act as their own negatives.
        queue_keys = self.queue.get().clone().to(q.dtype)
        keys = torch.cat(all_gather(k.detach()), dim=0)
        self.queue.append(keys.to(torch.float32))

    # InfoNCE: positive = matched key, negatives = queue
    logits_pos = (q * k).sum(dim=-1, keepdim=True)  # [B, 1]
    logits_neg = q @ queue_keys.T  # [B, K]
    logits = torch.cat([logits_pos, logits_neg], dim=1) / self.temperature
    targets = torch.zeros(q.shape[0], dtype=torch.long, device=q.device)
    loss = F.cross_entropy(logits, targets)

    with torch.no_grad():
        embedding = self.backbone.forward_teacher(view1).detach()

    out["loss"] = loss
    out["embedding"] = embedding
    out["queries"] = q
    out["keys"] = k
    self.log(
        f"{stage}/loss",
        loss,
        on_step=True,
        on_epoch=True,
        sync_dist=True,
    )
    return out
