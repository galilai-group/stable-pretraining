"""VISReg sliced Gaussianity regularizer."""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from stable_pretraining.utils import distributed

__all__ = ["VISRegLoss"]


class VISRegLoss(nn.Module):
    """VISReg sliced Gaussianity regularizer.

    For each view (leading dimension) the batch of embeddings is regularized
    toward an isotropic standard Gaussian via three terms:

    - **center**: penalizes non-zero feature means.
    - **scale**: penalizes per-feature standard deviations away from one.
    - **shape**: projects the standardized embeddings onto ``K`` random 1-D
      directions, sorts each projection over the batch, and matches it to the
      theoretical standard-normal quantiles (a sliced Wasserstein-2 distance
      to the standard normal).

    :param num_projections: Number of random 1-D projections ``K``. When
        ``None``, uses ``4 * D`` where ``D`` is the embedding dim (default: None).
    :param lambda_scale: Weight on the scale (unit-variance) term (default: 1.0).
    :param lambda_shape: Weight on the shape (sliced-quantile) term (default: 1.0).
    :param lambda_center: Weight on the center (zero-mean) term (default: 1.0).
    :param fused: Use the optional first-order fused Metal sort kernel on MPS
        (default: False). Requires full precision (float32; autocast falls back
        to PyTorch) and a batch size whose next power of two fits within the
        GPU's threadgroup limit (up to 1024). Leave disabled for higher-order
        gradients.

    Note:
        Statistics are computed over the batch dimension of each view
        independently, and the random projections are drawn fresh on every
        forward pass. Under DDP each rank regularizes its own local batch;
        gradients are then averaged across ranks by the framework.
    """

    def __init__(
        self,
        num_projections: Optional[int] = None,
        lambda_scale: float = 1.0,
        lambda_shape: float = 1.0,
        lambda_center: float = 1.0,
        fused: bool = False,
    ):
        super().__init__()
        self.K = num_projections
        self.lambda_scale = lambda_scale
        self.lambda_shape = lambda_shape
        self.lambda_center = lambda_center
        self.fused = fused
        self._warned_fallback = False
        self._cached_B = -1
        self._cached_target = None

    def _get_target(self, B: int, device, dtype) -> torch.Tensor:
        """Theoretical standard-normal quantiles for ``B`` sorted samples."""
        if self._cached_B != B:
            q = torch.linspace(1, B, B, device=device, dtype=torch.float32) / (B + 1)
            self._cached_target = torch.erfinv(2 * q - 1).mul_(math.sqrt(2))
            self._cached_B = B
        return self._cached_target.to(device=device, dtype=dtype)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """:param z: Embeddings [V, B, D] (views, batch, dim).

        :return: Scalar VISReg loss (center + scale + shape).
        """
        _, B, D = z.shape

        mu = z.mean(dim=1, keepdim=True)
        center_loss = mu.pow(2).mean()

        z_centered = z - mu
        std = z_centered.norm(dim=1).div(math.sqrt(B)) + 1e-6
        scale_loss = (std - 1.0).pow(2).mean()

        z_norm = z_centered / std.detach().unsqueeze(1)
        K = self.K if self.K is not None else 4 * D
        W = F.normalize(torch.randn(D, K, device=z.device, dtype=z.dtype), dim=0)
        p = z_norm @ W
        target = self._get_target(B, z.device, z.dtype)
        shape_loss = None
        if self.fused and not torch.compiler.is_compiling():
            from stable_pretraining.losses._mps_kernels import (
                can_use_visreg_mps_kernel,
                visreg_shape_loss_mps,
            )

            if can_use_visreg_mps_kernel(p):
                shape_loss = visreg_shape_loss_mps(p, target)
        if shape_loss is None:
            if self.fused and not self._warned_fallback:
                distributed.rank_zero_warn(
                    "Fused VISReg is unavailable for this input or environment. "
                    "Falling back to PyTorch."
                )
                self._warned_fallback = True
            p_sorted = p.sort(dim=1).values
            shape_loss = (p_sorted - target.view(1, B, 1)).pow(2).mean()

        return (
            self.lambda_scale * scale_loss
            + self.lambda_shape * shape_loss
            + self.lambda_center * center_loss
        )
