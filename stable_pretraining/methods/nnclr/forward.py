"""NNCLR forward function."""

from typing import Any

import torch
import torch.nn.functional as F

from stable_pretraining.callbacks.queue import (
    OnlineQueue,
    find_or_create_queue_callback,
)
from stable_pretraining.callbacks.queues import UnsortedQueue
from stable_pretraining.methods._common import _embed_views, _get_views_list

__all__ = ["nnclr"]


def _find_nearest_neighbors(query, support_set):
    """Find the nearest neighbor for each query embedding in the support set."""
    query_norm = torch.nn.functional.normalize(query, dim=1)
    support_norm = torch.nn.functional.normalize(support_set, dim=1)
    similarity = torch.mm(query_norm, support_norm.t())
    _, indices = similarity.max(dim=1)
    return support_set[indices]


def nnclr(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for NNCLR (Nearest-Neighbor Contrastive Learning).

    NNCLR learns representations by using the nearest neighbor of an augmented
    view from a support set of past embeddings as a positive pair. This encourages
    the model to learn representations that are similar for semantically similar
    instances, not just for different augmentations of the same instance.

    Args:
        self: Module instance (automatically bound) with required attributes:

            - backbone: Feature extraction network
            - projector: Projection head for embedding transformation
            - predictor: Prediction head used for the online view
            - nnclr_loss: NTXent contrastive loss function
            - queue (optional): ``UnsortedQueue`` of past first-view
              projections owned by the module, as in
              :class:`~stable_pretraining.methods.NNCLR`. When present it is
              used and updated here (no Trainer or ``OnlineQueue`` callback
              needed); otherwise the support set is an ``OnlineQueue``
              callback created from ``hparams.support_set_size`` and
              ``hparams.projection_dim``.
        batch: Either a list of view dicts (from MultiViewTransform) or
            a single dict (for validation/single-view)
        stage: Training stage ('train', 'val', or 'test')

    Returns:
        Dictionary containing:

            - 'embedding': Feature representations from backbone
            - 'loss': NTXent contrastive loss (during training only)
            - 'nnclr_support_set': Projections to be added to the support set
              queue (``OnlineQueue`` mode only)
            - 'label': Labels if present (for probes/callbacks)

    Note:
        Introduced in the NNCLR paper :cite:`dwibedi2021little`.

    Example:
        ::

            import torch
            import stable_pretraining as spt
            from stable_pretraining.forward import nnclr

            backbone = spt.backbone.from_torchvision("resnet50")
            module = spt.Module(
                forward=nnclr,
                backbone=backbone,
                projector=torch.nn.Linear(2048, 256),
                predictor=torch.nn.Linear(256, 256),
                nnclr_loss=spt.losses.NTXEntLoss(temperature=0.5),
                support_set_size=16384,
                projection_dim=256,
                optim={"optimizer": {"type": "LARS", "lr": 5}},
            )
    """
    out = {}

    views = _get_views_list(batch)
    if views is not None:
        # Multi-view training - NNCLR requires exactly 2 views
        if len(views) != 2:
            raise ValueError(
                f"NNCLR requires exactly 2 views, got {len(views)}. "
                "For other configurations, please implement a custom forward function."
            )

        embeddings = _embed_views(self.backbone, [view["image"] for view in views])
        out["embedding"] = torch.cat(embeddings, dim=0)

        # Concatenate labels for callbacks
        if "label" in views[0]:
            out["label"] = torch.cat([view["label"] for view in views], dim=0)

        if self.training and isinstance(getattr(self, "queue", None), UnsortedQueue):
            out["loss"] = _nnclr_own_queue_loss(self, self.queue, embeddings)
            self.log(
                f"{stage}/loss",
                out["loss"],
                on_step=True,
                on_epoch=True,
                sync_dist=True,
            )
        elif self.training:
            if not hasattr(self, "_nnclr_queue_callback"):
                self._nnclr_queue_callback = find_or_create_queue_callback(
                    self.trainer,
                    key="nnclr_support_set",
                    queue_length=self.hparams.support_set_size,
                    dim=self.hparams.projection_dim,
                )
            queue_callback = self._nnclr_queue_callback

            projections = [self.projector(emb) for emb in embeddings]
            proj_q, proj_k = projections[0], projections[1]

            support_set = OnlineQueue._shared_queues.get(queue_callback.key).get()

            if support_set is not None and len(support_set) > 0:
                pred_q = self.predictor(proj_q)
                pred_k = self.predictor(proj_k)

                nn_k = _find_nearest_neighbors(proj_k, support_set).detach()
                nn_q = _find_nearest_neighbors(proj_q, support_set).detach()

                loss_a = self.nnclr_loss(pred_q, nn_k)
                loss_b = self.nnclr_loss(pred_k, nn_q)
                out["loss"] = (loss_a + loss_b) / 2.0
            else:
                # Fallback to SimCLR style loss if queue is empty
                out["loss"] = self.nnclr_loss(proj_q, proj_k)

            self.log(
                f"{stage}/loss",
                out["loss"],
                on_step=True,
                on_epoch=True,
                sync_dist=True,
            )

            # The key here must match the `key` argument of the `OnlineQueue` callback
            out["nnclr_support_set"] = torch.cat(projections)

    else:
        # Single-view validation
        out["embedding"] = self.backbone(batch["image"])
        if "label" in batch:
            out["label"] = batch["label"]

    return out


def _nearest_neighbour(query: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
    """For each row in ``query``, return the closest row in ``support`` (cosine)."""
    q = F.normalize(query, dim=-1)
    s = F.normalize(support, dim=-1)
    sim = q @ s.T
    idx = sim.argmax(dim=1)
    return support[idx]


def _nnclr_own_queue_loss(self, queue, embeddings) -> torch.Tensor:
    """NNCLR loss with a queue owned by the module (the NNCLR class).

    The first view's detached projections are appended to ``queue`` before the
    nearest-neighbour lookup. While the queue holds fewer than two entries, the
    other view's projection is the target.
    """
    h1, h2 = embeddings
    z1 = self.projector(h1)
    z2 = self.projector(h2)
    p1 = self.predictor(z1)
    p2 = self.predictor(z2)

    # Maintain queue with current projections (detached)
    with torch.no_grad():
        support = queue.append(z1.detach().to(torch.float32))
    # Need at least a couple of items in the queue before NN lookup is meaningful;
    # fall back to z2/z1 directly during warmup.
    if support.shape[0] < 2:
        target1, target2 = z2.detach(), z1.detach()
    else:
        target1 = _nearest_neighbour(z1.detach(), support).to(z1.dtype)
        target2 = _nearest_neighbour(z2.detach(), support).to(z2.dtype)

    return (self.nnclr_loss(p1, target2) + self.nnclr_loss(p2, target1)) / 2
