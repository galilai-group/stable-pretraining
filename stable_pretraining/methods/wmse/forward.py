"""W-MSE forward function."""

from typing import Any

import torch
import torch.nn.functional as F

from stable_pretraining.methods._common import _embed_views, _get_views_list

__all__ = ["wmse"]


def _eigen_whiten(z: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """ZCA-style whiten ``[B, D]``.

    Uses the symmetric eigendecomposition of the (B-centred) covariance.
    Forced into fp32 (``eigh`` has no fp16 kernel).
    """
    orig_dtype = z.dtype
    # Disable autocast so the float() cast actually sticks.
    with torch.amp.autocast(device_type=z.device.type, enabled=False):
        z32 = z.float()
        z32 = z32 - z32.mean(dim=0, keepdim=True)
        cov = (z32.T @ z32) / max(z32.shape[0] - 1, 1)
        cov = (cov + cov.T) * 0.5
        try:
            eigvals, eigvecs = torch.linalg.eigh(cov)
        except NotImplementedError:
            # TODO(torch>=2.14): MPS has native eigh; keep try/except for other backends (e.g. torch_tpu).
            eigvals, eigvecs = torch.linalg.eigh(cov.cpu())
            eigvals = eigvals.to(cov.device)
            eigvecs = eigvecs.to(cov.device)
        eigvals = eigvals.clamp(min=eps)
        inv_sqrt = eigvecs @ torch.diag(eigvals.rsqrt()) @ eigvecs.T
        out = z32 @ inv_sqrt
    return out.to(orig_dtype)


# Backward-compat alias
_cholesky_whiten = _eigen_whiten


def wmse(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for W-MSE (Whitening Mean-Squared Error).

    W-MSE whitens the projections of both views jointly (so they share the
    same batch statistics), L2-normalizes the whitened vectors and minimizes
    the mean squared error between paired views. Whitening removes
    second-order redundancy without negatives or a stop-gradient.

    Args:
        self: Module instance (automatically bound) with required attributes:
            - backbone: Feature extraction network
            - projector: Projection head
            - eps: Eigenvalue floor of the whitening (e.g. ``1e-3``)
        batch: Either a list of view dicts (from MultiViewTransform) or
            a single dict (for validation/single-view)
        stage: Training stage ('train', 'val', or 'test')

    Returns:
        Dictionary containing:
            - 'embedding': Feature representations from backbone
            - 'loss': MSE between whitened, normalized projections (during
              training only)
            - 'label': Labels if present (for probes/callbacks)

    Note:
        Introduced in the W-MSE paper :cite:`ermolov2021whitening`. The
        whitening is ZCA-style, from the symmetric eigendecomposition of the
        batch covariance, computed in fp32.

    Example:
        ::

            import torch
            import stable_pretraining as spt
            from stable_pretraining.forward import wmse

            backbone = spt.backbone.from_torchvision("resnet50")
            module = spt.Module(
                forward=wmse,
                backbone=backbone,
                projector=torch.nn.Linear(2048, 64),
                eps=1e-3,
                optim={"optimizer": {"type": "Adam", "lr": 1e-3}},
            )
    """
    out = {}

    views = _get_views_list(batch)
    if views is not None:
        # Multi-view training - W-MSE requires exactly 2 views
        if len(views) != 2:
            raise ValueError(
                f"WMSE requires exactly 2 views, got {len(views)}. "
                "For other configurations, please implement a custom forward function."
            )

        embeddings = _embed_views(self.backbone, [view["image"] for view in views])
        out["embedding"] = torch.cat(embeddings, dim=0)

        # Concatenate labels for callbacks (probes need this)
        if "label" in views[0]:
            out["label"] = torch.cat([view["label"] for view in views], dim=0)

        if self.training:
            projections = [self.projector(emb) for emb in embeddings]

            # Whiten the *concatenated* batch jointly so both views see the same
            # statistics (matches the paper).
            z = torch.cat(projections, dim=0)
            zw = _eigen_whiten(z, eps=self.eps)
            zw = F.normalize(zw, dim=-1)
            zw1, zw2 = zw.chunk(2, dim=0)

            out["loss"] = F.mse_loss(zw1, zw2)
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
