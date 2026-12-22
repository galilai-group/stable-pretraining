"""SCE forward function."""

from typing import Any

import torch
import torch.nn.functional as F

from stable_pretraining.utils import all_gather

__all__ = ["sce"]


def _sce_step(self, view1, view2, update_queue: bool):
    """Compute the SCE loss of one step and optionally enqueue the keys.

    Shared by :func:`sce` and :class:`~stable_pretraining.methods.SCE`. The
    loss uses only the keys queued by previous steps; the current teacher keys
    (gathered from all ranks under DDP) are appended afterwards.

    Args:
        self: Module with ``backbone``/``projector`` teacher-student wrappers,
            ``sce_loss`` and ``queue``.
        view1: Student (query) view.
        view2: Teacher (key) view.
        update_queue: Whether to append the current keys to the queue.

    Returns:
        Tuple ``(loss, queries, keys)``; queries and keys are L2-normalised.
    """
    # Student representations
    q = self.projector.forward_student(self.backbone.forward_student(view1))
    q = F.normalize(q, dim=-1)

    # Momentum teacher representations
    with torch.no_grad():
        k = self.projector.forward_teacher(self.backbone.forward_teacher(view2))
        k = F.normalize(k, dim=-1)

    # Use only previously stored teacher keys
    queue_keys = self.queue.get().detach().clone().to(device=q.device, dtype=q.dtype)
    loss = self.sce_loss(q, k, queue_keys)

    # Gather teacher keys from all ranks before updating the queue
    if update_queue:
        with torch.no_grad():
            global_keys = torch.cat(all_gather(k.detach()), dim=0)
            self.queue.append(global_keys.to(dtype=torch.float32))
    return loss, q, k


def sce(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for Similarity Contrastive Estimation.

    Args:
        self: Module with student/teacher backbone and projector,
            an SCELoss instance, and an embedding queue.
        batch: Two augmented views for training, or a single
            image for evaluation. Labels are optional.
        stage: Training stage, such as "fit" or "validate".

    Returns:
        Dictionary containing embeddings, optional labels,
        and SCE loss, queries, and keys during training.

    Note:
        Introduced in :cite:`denize2023similarity`. Requires the
        ``TeacherStudentCallback`` to update the EMA teacher.
        The queue is read before inserting current keys.
        Under DDP, teacher keys are gathered from all ranks
        and inserted in rank order, so all ranks maintain
        the same queue. Equal per-rank batch sizes are required.
    """
    # 1. Read the images and optional labels
    if "views" in batch:
        views = batch["views"]

        if len(views) != 2:
            raise ValueError("SCE requires exactly two augmented views.")

        view1 = views[0]["image"]
        view2 = views[1]["image"]
        label = batch.get("label", views[0].get("label"))

    elif "view1" in batch:
        view1 = batch["view1"]
        view2 = batch.get("view2")
        label = batch.get("label")

    elif "image" in batch:
        view1 = batch["image"]
        view2 = None
        label = batch.get("label")

    else:
        raise ValueError("SCE received an unsupported batch format.")

    # 2. Extract features for probes and evaluation
    with torch.no_grad():
        embedding = self.backbone.forward_teacher(view1).detach()

    out = {"embedding": embedding}

    if label is not None:
        out["label"] = label

    # 3. Evaluation never modifies the queue
    is_training = self.training and stage in ("fit", "train", None)

    if not is_training:
        return out

    if view2 is None:
        raise ValueError("SCE training requires two augmented views.")

    # 4. Loss against previously queued keys, then enqueue the current keys
    loss, q, k = _sce_step(self, view1, view2, update_queue=True)

    out["loss"] = loss
    out["queries"] = q
    out["keys"] = k
    self.log(
        f"{stage}/loss",
        loss,
        on_step=True,
        on_epoch=True,
        sync_dist=True,
        prog_bar=True,
    )

    return out
