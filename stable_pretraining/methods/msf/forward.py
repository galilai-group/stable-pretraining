"""MSF forward function."""

from typing import Any

import torch

from stable_pretraining.methods._common import _embed_views, _get_views_list

__all__ = ["msf"]


def _msf_enqueue(queue, target: torch.Tensor) -> torch.Tensor:
    """Enqueue the MSF targets of all ranks and return the memory bank.

    Under DDP the targets are gathered across ranks first, so every rank
    appends the same global batch and holds the same bank (DDP also
    broadcasts rank 0's buffers at each forward, which would otherwise
    overwrite the other ranks' entries).
    """
    from stable_pretraining.utils.distributed import all_gather

    return queue.append(torch.cat(all_gather(target.contiguous()), dim=0))


def msf(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for MSF (Mean Shift for Self-Supervised Learning).

    MSF extends BYOL: instead of matching only the teacher projection of the
    other view, the student prediction is pulled toward the ``topk`` nearest
    neighbours of that target in a memory bank of past teacher projections.

    Args:
        self: Module instance with required attributes:
            - backbone: TeacherStudentWrapper for feature extraction
            - projector: TeacherStudentWrapper for projection head
            - predictor: Online network predictor
            - queue: UnsortedQueue memory bank of teacher projections
            - msf_loss: MSFLoss with the number of nearest neighbours ``topk``
        batch: Either a list of view dicts (from MultiViewTransform) or
            a single dict (for validation/single-view)
        stage: Training stage ('train', 'val', or 'test')

    Returns:
        Dictionary containing:
            - 'embedding': Feature representations from teacher backbone (EMA target)
            - 'loss': MSF loss (during training only)
            - 'label': Labels if present (for probes/callbacks)

    Note:
        Introduced in the MSF paper :cite:`koohpayegani2021mean`.
        The loss is asymmetric as in the paper: ``views[0]`` is the query and
        ``views[1]`` is the target. Only the target's teacher projection is
        added to the memory bank before the neighbour search, so the query
        view's own teacher embedding is never in the bank.
        Under DDP the target projections of all ranks are gathered before
        they are enqueued, so every rank holds the same global memory bank.

    Example:
        ::

            import torch
            import stable_pretraining as spt
            from stable_pretraining.callbacks.queues import UnsortedQueue
            from stable_pretraining.forward import msf

            backbone = spt.TeacherStudentWrapper(
                spt.backbone.from_torchvision("resnet50")
            )
            projector = spt.TeacherStudentWrapper(torch.nn.Linear(2048, 256))
            module = spt.Module(
                forward=msf,
                backbone=backbone,
                projector=projector,
                predictor=torch.nn.Linear(256, 256),
                queue=UnsortedQueue(max_length=16384, shape=(256,)),
                msf_loss=spt.losses.MSFLoss(topk=5),
                optim={"optimizer": {"type": "LARS", "lr": 0.5}},
            )
    """
    out = {}

    views = _get_views_list(batch)
    if views is not None:
        if len(views) != 2:
            raise ValueError(
                f"MSF requires exactly 2 views, got {len(views)}. "
                "For other configurations, please implement a custom forward function."
            )

        images = [view["image"] for view in views]

        if "label" in views[0]:
            out["label"] = torch.cat([view["label"] for view in views], dim=0)

        with torch.no_grad():
            target_features = _embed_views(self.backbone.forward_teacher, images)
        out["embedding"] = torch.cat(target_features, dim=0).detach()

        if not self.training:
            return out

        with torch.no_grad():
            target_proj = torch.nn.functional.normalize(
                self.projector.forward_teacher(target_features[1]), dim=-1
            ).float()
            # Enqueue only the target view (of all ranks) before the search
            bank = _msf_enqueue(self.queue, target_proj)

        online_feature = self.backbone.forward_student(images[0])
        online_pred = self.predictor(self.projector.forward_student(online_feature))

        # Asymmetric loss: the query view predicts the target view
        out["loss"] = self.msf_loss(online_pred, target_proj, bank)
        self.log(
            f"{stage}/loss",
            out["loss"],
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            prog_bar=True,
        )

    else:
        if "label" in batch:
            out["label"] = batch["label"]

        with torch.no_grad():
            out["embedding"] = self.backbone.forward_teacher(batch["image"]).detach()

    return out
