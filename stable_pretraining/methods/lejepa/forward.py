"""LeJEPA forward function."""

from typing import Any

import torch

from stable_pretraining.methods._common import _get_views_by_prefix

from .modules import SlicedEppsPulley

__all__ = ["lejepa"]


def lejepa(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for LeJEPA :cite:`balestriero2025lejepa`.

    In training mode every view goes through the backbone and the projector;
    the invariance term is the MSE between each view's projection and the
    mean projection of the global views, and ``loss = inv_loss + lamb * sigreg_loss``.
    In eval mode the single view ``"image"`` is only embedded.

    Args:
        self: Module instance (automatically bound) with required attributes:

            - backbone: Maps images ``[N, C, H, W]`` to features ``[N, D]``
            - projector: Projection head applied to the backbone features
            - sigreg: :class:`SlicedEppsPulley` regularizer
            - lamb: Weight of the SIGReg term

        batch: Named views ``{"views": {"global_0": {"image": ...}, ...,
            "local_0": {"image": ...}, ...}}`` (or the named views directly,
            as produced by MultiViewTransform) for training; ``{"image": ...}``
            for evaluation.
        stage: Training stage ('fit', 'validate', 'test' or 'predict').

    Returns:
        Dictionary containing:

            - 'embedding': Backbone features of the global views ``[G * N, D]``
              (detached) in training, of ``"image"`` ``[N, D]`` otherwise
            - 'loss', 'inv_loss', 'sigreg_loss': Total loss and its terms
              (training only)
            - 'label': Labels if present (of the global views in training)
    """
    out = {}
    if self.training:
        global_views, local_views, _ = _get_views_by_prefix(batch)
        assert global_views is not None and local_views, (
            "global_views and local_views must be provided in training mode"
        )
        global_images = [view["image"] for view in global_views]
        local_images = [view["image"] for view in local_views]

        g_features = self.backbone(torch.cat(global_images))
        l_features = self.backbone(torch.cat(local_images))

        all_features = torch.cat([g_features, l_features])
        all_projected = self.projector(all_features)

        bs = global_images[0].shape[0]
        n_views = len(global_images) + len(local_images)
        all_projected = all_projected.view(n_views, bs, -1)

        loss, inv_loss, sigreg_loss = _lejepa_loss(
            all_projected, len(global_images), self.sigreg, self.lamb
        )

        out["loss"] = loss
        out["embedding"] = g_features.detach()
        out["inv_loss"] = inv_loss
        out["sigreg_loss"] = sigreg_loss
        if "label" in global_views[0]:
            out["label"] = torch.cat([view["label"] for view in global_views])
        for name in ("loss", "inv_loss", "sigreg_loss"):
            self.log(
                f"{stage}/{name}",
                out[name],
                on_step=True,
                on_epoch=True,
                sync_dist=True,
                prog_bar=name == "loss",
            )
        return out

    assert "image" in batch, "images must be provided in eval mode"
    out["embedding"] = self.backbone(batch["image"])
    if "label" in batch:
        out["label"] = batch["label"]
    return out


def _lejepa_loss(
    all_projected: torch.Tensor,
    n_global: int,
    sigreg: SlicedEppsPulley,
    lamb: float,
):
    """Compute the LeJEPA loss.

    :param all_projected: All view projections [V, N, K].
    :param n_global: Number of global views.
    :param sigreg: SlicedEppsPulley module.
    :param lamb: SIGReg weight λ.
    :return: Tuple of (total_loss, inv_loss, sigreg_loss).
    """
    centers = all_projected[:n_global].mean(0)  # [N, K]
    inv_loss = (centers.unsqueeze(0) - all_projected).square().mean()

    sigreg_loss = sigreg(all_projected.reshape(-1, all_projected.size(-1)))

    loss = inv_loss + lamb * sigreg_loss
    return loss, inv_loss, sigreg_loss
