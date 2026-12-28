"""SwAV forward functions.

:func:`swav` is the method's algorithm (used by :class:`SwAV`);
:func:`swav_joint` is the earlier two-view variant with a joint Sinkhorn-Knopp,
kept for ``spt.Module(forward=...)`` users.
"""

from typing import Any

import torch
import torch.nn.functional as F

from stable_pretraining.callbacks.queue import (
    OnlineQueue,
    find_or_create_queue_callback,
)
from stable_pretraining.methods._common import (
    _embed_views,
    _get_views_by_prefix,
    _get_views_list,
)

__all__ = ["swav", "swav_joint"]


def swav(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for SwAV (Swapping Assignments between Views).

    Every view is encoded, projected and scored against the L2-normalized
    prototypes; Sinkhorn-Knopp turns each view's scores into codes
    independently (as in the original implementation). The loss is the
    swapped prediction averaged over every unordered (global view, other view)
    pair, in both directions; local views are predicted from and predict the
    global views but are never paired with each other.

    Args:
        self: Module instance (automatically bound) with required attributes:

            - backbone: Feature extractor returning ``[B, D]``
            - projector: Projection head (the class ends it with ``L2Norm``)
            - prototypes: ``nn.Linear(proj_dim, n_prototypes, bias=False)``;
              its weight is renormalized in place at every training step
            - swav_loss: SwAVLoss (its ``sinkhorn`` and ``swapped_prediction``)
        batch: A dict of named views whose keys start with ``"global"`` or
            ``"local"`` (multi-crop), ``{"views": [...]}`` with a list of views
            (all treated as global), or a single-view dict with ``"image"``.
        stage: Stage name passed by :class:`~stable_pretraining.Module`, used
            as the logging prefix.

    Returns:
        Dictionary containing:

            - 'embedding': Backbone features of the global views
              (``[n_global * B, D]``) or of the single view (``[B, D]``)
            - 'loss': SwAV swapped-prediction loss (training only)
            - 'label': Labels if present, repeated to match 'embedding'

    Note:
        Introduced in the SwAV paper :cite:`caron2020unsupervised`.
        Up to stable-pretraining 0.1.8, ``spt.forward.swav`` was the two-view
        variant with a joint Sinkhorn-Knopp and optional queue, now named
        :func:`swav_joint`; use that name to keep its behaviour.
    """
    out = {}
    if "image" in batch:
        # Single view: backbone embedding for probes.
        out["embedding"] = self.backbone(batch["image"])
        if "label" in batch:
            out["label"] = batch["label"]
        return out

    if isinstance(batch.get("views"), list):
        global_views, local_views = list(batch["views"]), []
    else:
        global_views, local_views, _ = _get_views_by_prefix(batch)
    views = [view["image"] for view in global_views + local_views]
    n_global = len(global_views)
    if "label" in global_views[0]:
        out["label"] = torch.cat([view["label"] for view in global_views], dim=0)

    # Encode + project every view.
    hs = _embed_views(self.backbone, views)
    out["embedding"] = torch.cat([hs[i] for i in range(n_global)], dim=0).detach()
    if not self.training:
        return out
    zs = [self.projector(h) for h in hs]

    # Renormalise prototypes ONCE (in-place is fine when done before any
    # forward through them — only one version bump per training step).
    with torch.no_grad():
        w = F.normalize(self.prototypes.weight.data, dim=1, p=2)
        self.prototypes.weight.data.copy_(w)

    # Compute scores for every view through the (now unit-norm) prototypes.
    scores = [self.prototypes(F.normalize(z, dim=1, p=2)) for z in zs]

    # Sinkhorn assignments (no_grad) for every view independently.
    with torch.no_grad():
        qs = [self.swav_loss.sinkhorn(s) for s in scores]

    # Swapped-prediction loss across all unordered (global, other) pairs.
    loss = 0.0
    n_pairs = 0
    for i in range(n_global):
        for j in range(i + 1, len(views)):
            loss = loss + self.swav_loss.swapped_prediction(scores[i], qs[j])
            loss = loss + self.swav_loss.swapped_prediction(scores[j], qs[i])
            n_pairs += 2
    loss = loss / max(n_pairs, 1)

    out["loss"] = loss
    self.log(
        f"{stage}/loss",
        out["loss"],
        on_step=True,
        on_epoch=True,
        sync_dist=True,
    )
    return out


def swav_joint(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for SwAV with one Sinkhorn-Knopp over both views.

    SwAV learns representations by predicting the cluster assignment (code) of one
    view from the representation of another view. For small-batch training, this function
    manages a feature queue to stabilize the training process.

    Note:
        Up to stable-pretraining 0.1.8, ``spt.forward.swav`` was this variant,
        now named ``swav_joint``: two views, codes from a single Sinkhorn-Knopp
        over both views (and the optional queue). ``spt.forward.swav`` is now the
        forward function of :class:`~stable_pretraining.methods.SwAV`
        (Sinkhorn-Knopp per view, multi-crop) :cite:`caron2020unsupervised`.

    Example:
        ::

            import torch
            import stable_pretraining as spt
            from stable_pretraining.forward import swav_joint

            backbone = spt.backbone.from_torchvision("resnet50")
            prototypes = torch.nn.Linear(128, 3000, bias=False)
            module = spt.Module(
                forward=swav_joint,
                backbone=backbone,
                projector=torch.nn.Linear(2048, 128),
                prototypes=prototypes,
                swav_loss=spt.losses.SwAVLoss(),
                optim={"optimizer": {"type": "LARS", "lr": 5}},
            )
    """
    out = {}
    views = _get_views_list(batch)

    if views is not None:
        embeddings = _embed_views(self.backbone, [view["image"] for view in views])
        out["embedding"] = torch.cat(embeddings, dim=0)

        if "label" in views[0]:
            out["label"] = torch.cat([view["label"] for view in views], dim=0)

        if self.training:
            projections = [self.projector(emb) for emb in embeddings]
            proj1, proj2 = projections[0], projections[1]

            queue_feats = None
            use_queue_logic = hasattr(self, "use_queue") and self.use_queue

            if use_queue_logic:
                if not hasattr(self, "_swav_queue_callback"):
                    self._swav_queue_callback = find_or_create_queue_callback(
                        self.trainer,
                        key="swav_queue",
                        queue_length=self.queue_length,
                        dim=self.projection_dim,
                    )
                queue = OnlineQueue._shared_queues.get(self._swav_queue_callback.key)

                if (
                    queue is not None
                    and len(queue.get()) > 0
                    and self.trainer.current_epoch >= self.start_queue_at_epoch
                ):
                    queue_feats = queue.get().clone().detach().to(proj1.device)

                out["swav_queue"] = torch.cat(projections).detach()

            out["loss"] = self.swav_loss(proj1, proj2, self.prototypes, queue_feats)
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
