"""ReSSL forward function."""

from typing import Any

import torch

from stable_pretraining.methods._common import _get_views_list
from stable_pretraining.utils import all_gather

__all__ = ["ressl"]


def ressl(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for ReSSL (Relational Self-Supervised Learning).

    ReSSL learns representations by matching student and momentum-teacher
    similarity distributions over a memory queue. The teacher processes a
    weakly augmented view, while the student processes a strongly augmented
    view of the same images.

    During training, teacher projections are gathered across distributed
    processes and appended to the queue after computing the loss.

    Args:
        self: Module instance (automatically bound) with required attributes:
            - backbone: Teacher-student wrapper for feature extraction.
            - projector: Teacher-student wrapper for projection.
            - ressl_loss: ReSSL relational distribution matching loss.
            - queue: Memory queue containing teacher projections.
        batch: Input batch containing either two augmented views or a single
            image. Multi-view batches must provide exactly two views:
            - views[0]: Weak augmentation for the teacher.
            - views[1]: Strong augmentation for the student.
            Each view contains an "image" tensor of shape [N, C, H, W]
            and may contain a "label" tensor of shape [N].
        stage: Training stage ("train", "val", or "test").

    Returns:
        Dictionary containing:
            - "embedding": Detached student backbone features.
            - "loss": ReSSL loss during multi-view training only.
            - "label": Labels if present in the input batch.

    Raises:
        ValueError: If a multi-view batch does not contain exactly two views.

    Notes:
        Teacher features are computed without gradients. The local teacher
        batch is shuffled before encoding to randomize SplitBatchNorm groups.
        The memory queue is updated only during training.

        Single-view evaluation returns student embeddings without computing
        the ReSSL loss. Multi-view evaluation returns student embeddings for
        the strongly augmented view, also without computing the loss.

        Teacher parameters are updated via EMA of student parameters by the
        TeacherStudentCallback, independently of this function.
    """
    out = {}
    views = _get_views_list(batch)

    if views is None:
        # Single-view evaluation returns student features without SSL loss.
        if "label" in batch:
            out["label"] = batch["label"]

        with torch.no_grad():
            features = self.backbone.forward_student(batch["image"])

        out["embedding"] = features.detach()
        return out

    if len(views) != 2:
        raise ValueError(f"ReSSL requires two views, got {len(views)}")

    weak_view = views[0]["image"]
    strong_view = views[1]["image"]

    if "label" in views[0]:
        out["label"] = views[0]["label"]

    if not self.training:
        with torch.no_grad():
            student_features = self.backbone.forward_student(strong_view)
        out["embedding"] = student_features.detach()
        return out

    student_features = self.backbone.forward_student(strong_view)
    out["embedding"] = student_features.detach()

    # Shuffle the local teacher batch to randomize SplitBatchNorm groups.
    with torch.no_grad():
        shuffle = torch.randperm(weak_view.shape[0], device=weak_view.device)
        unshuffle = torch.argsort(shuffle)
        teacher_features = self.backbone.forward_teacher(weak_view[shuffle])
        teacher_projection = self.projector.forward_teacher(teacher_features)
        teacher_projection = torch.nn.functional.normalize(teacher_projection, dim=-1)[
            unshuffle
        ]

    student_projection = self.projector.forward_student(student_features)
    student_projection = torch.nn.functional.normalize(student_projection, dim=-1)

    # Clone the queue to protect autograd from the subsequent in-place update.
    queue_snapshot = self.queue.get().detach().clone()
    out["loss"] = self.ressl_loss(
        student_projection,
        teacher_projection,
        queue_snapshot,
    )

    with torch.no_grad():
        keys = torch.cat(all_gather(teacher_projection.detach()), dim=0)
        self.queue.append(keys)

    self.log(
        f"{stage}/loss",
        out["loss"],
        on_step=True,
        on_epoch=True,
        sync_dist=True,
        prog_bar=True,
    )
    return out
