"""Poly-View forward function."""

from typing import Any

import torch

from stable_pretraining.methods._common import _get_views_list

__all__ = ["poly_view"]


def poly_view(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for Poly-View contrastive learning.

    Generalizes :func:`simclr` from 2 to ``M`` augmented views per sample. All
    views are encoded and projected in one call, and the ``M`` projections are
    passed together to a poly-view loss.

    Args:
        self: Module instance (automatically bound) with required attributes:

            - backbone: Feature extraction network
            - projector: Projection head mapping features to latent space
            - poly_view_loss: :class:`~stable_pretraining.losses.PVCLoss` or
              :class:`~stable_pretraining.losses.SufficientStatisticsLoss`

        batch: Either ``M >= 2`` views (from MultiViewTransform, as a list or a
            dict of named views) or a single dict (for validation/single-view)
        stage: Training stage ('train', 'val', or 'test')

    Returns:
        Dictionary containing:

            - 'embedding': Backbone features of all views, ``[M * B, D]``,
              view-major (all samples of view 0, then view 1, ...)
            - 'loss': Poly-view contrastive loss (during training only)
            - 'label': Labels aligned with 'embedding' (if present)

    Raises:
        ValueError: If a multi-view batch has fewer than 2 views, or views of
            different shapes.

    Note:
        Introduced in the Poly-View paper :cite:`shidani2024polyview`. With two
        views every poly-view loss equals NT-Xent.

        The views are concatenated and encoded in a single backbone call, so
        BatchNorm normalizes over all ``M * B`` views together rather than over
        each view's ``B`` samples. This follows the paper (one ``net(X_a)`` call
        over all views in Algorithm 1, with synchronized BatchNorm) and
        SimCLR's `reference implementation
        <https://github.com/google-research/simclr/blob/master/tf2/model.py>`_,
        and keeps the BatchNorm batch the
        same size as ``M`` varies. :func:`simclr` encodes each view separately,
        so with two views the two functions agree exactly only for backbones
        and projectors without BatchNorm.

    Example:
        ::

            import torch
            import stable_pretraining as spt
            from stable_pretraining.forward import poly_view

            backbone = spt.backbone.from_torchvision("resnet50")
            module = spt.Module(
                forward=poly_view,
                backbone=backbone,
                projector=torch.nn.Linear(2048, 128),
                poly_view_loss=spt.losses.PVCLoss(temperature=0.1),
                optim={"optimizer": {"type": "LARS", "lr": 5}},
            )
    """
    out = {}

    views = _get_views_list(batch)
    if views is not None:
        if len(views) < 2:
            raise ValueError(
                f"Poly-view requires at least 2 views, got {len(views)}. "
                "Use MultiViewTransform with M >= 2 transforms."
            )

        images = [view["image"] for view in views]
        if any(img.shape != images[0].shape for img in images):
            raise ValueError(
                "Poly-view encodes all views in one backbone call, so every view "
                "must have the same shape; got "
                f"{[tuple(img.shape) for img in images]}."
            )
        # One call over all views (view-major), so BatchNorm statistics cover
        # all M * B views, as in the paper, instead of B samples per view.
        out["embedding"] = self.backbone(torch.cat(images, dim=0))

        # Concatenate labels for callbacks (probes need this)
        if "label" in views[0]:
            out["label"] = torch.cat([view["label"] for view in views], dim=0)

        if self.training:
            projections = self.projector(out["embedding"]).chunk(len(views))
            out["loss"] = self.poly_view_loss(list(projections))
            self.log(
                f"{stage}/loss",
                out["loss"],
                on_step=True,
                on_epoch=True,
                sync_dist=True,
            )
    else:
        # Single-view validation
        out["embedding"] = self.backbone(batch["image"])
        if "label" in batch:
            out["label"] = batch["label"]

    return out
