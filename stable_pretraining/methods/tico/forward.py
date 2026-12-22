"""TiCO forward function."""

from typing import Any

import torch
import torch.nn.functional as F

from stable_pretraining.methods._common import _get_views_list

__all__ = ["tico"]


def tico(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for TiCO (Transformation Invariance and Covariance Contrast).

    TiCO maximizes the cosine similarity between two views' unit-norm
    projections and penalizes their alignment with the principal directions of
    an exponential moving average of the projection covariance, which acts as
    a soft memory bank.

    Args:
        self: Module instance (automatically bound) with required attributes:

            - backbone: Feature extraction network
            - projector: Projection head
            - C: ``[P, P]`` buffer holding the EMA covariance of the
              projections (updated in place during training)
            - beta: EMA momentum of the covariance
            - rho: Weight of the covariance-contrast term
        batch: Either exactly two views (from MultiViewTransform, as a list
            or as named views) or a single dict with ``"image"`` (validation /
            single-view input).
        stage: Training stage ('train', 'val', or 'test')

    Returns:
        Dictionary containing:

            - 'embedding': Backbone features ([2B, D] with two views)
            - 'loss': Invariance plus ``rho`` times covariance contrast
              (during training only)
            - 'label': Labels if present (for probes/callbacks)

    Note:
        Introduced in the TiCo paper :cite:`zhu2022tico`. The EMA covariance
        is updated from the unit-norm projections of both views, with each
        GPU's local batch (it is not synchronized across DDP ranks).

    Example:
        ::

            import torch
            import stable_pretraining as spt
            from stable_pretraining.forward import tico

            module = spt.Module(
                forward=tico,
                backbone=spt.backbone.from_torchvision("resnet50"),
                projector=torch.nn.Linear(2048, 256),
                C=torch.zeros(256, 256),
                beta=0.9,
                rho=20.0,
            )
    """
    out = {}

    views = _get_views_list(batch)
    if views is not None:
        if len(views) != 2:
            raise ValueError(f"TiCO requires exactly 2 views, got {len(views)}.")
        h1 = self.backbone(views[0]["image"])
        h2 = self.backbone(views[1]["image"])
        out["embedding"] = torch.cat([h1, h2], dim=0)
        if "label" in views[0]:
            out["label"] = torch.cat([view["label"] for view in views], dim=0)

        if self.training:
            # Always work on unit-norm projections so the running covariance is
            # bounded — without this, ``z^T C z`` can explode during training.
            z1n = F.normalize(self.projector(h1), dim=-1)
            z2n = F.normalize(self.projector(h2), dim=-1)

            # Update EMA covariance from both unit-norm views.
            with torch.no_grad():
                z_cat = torch.cat([z1n, z2n], dim=0).float()
                z_cat = z_cat - z_cat.mean(dim=0, keepdim=True)
                B = z_cat.shape[0]
                C_batch = (z_cat.T @ z_cat) / max(B - 1, 1)
                self.C.mul_(self.beta).add_(C_batch, alpha=1 - self.beta)

            # Invariance: 2 - 2·cos(z1, z2) ≥ 0
            inv = 2 - 2 * (z1n * z2n).sum(dim=-1).mean()

            # Covariance contrast — penalise alignment of student projections
            # with the principal directions of the running covariance.
            C = self.C.detach().to(z1n.dtype)
            cov_term = (z1n @ C * z1n).sum(dim=-1).mean()

            out["loss"] = inv + self.rho * cov_term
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
