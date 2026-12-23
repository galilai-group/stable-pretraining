"""MaskFeat forward function."""

from math import pi
from typing import Any

import torch
import torch.nn.functional as F

__all__ = ["maskfeat"]


def _hog_per_patch(
    images: torch.Tensor, patch_size: int, n_bins: int = 9
) -> torch.Tensor:
    """Compute a per-patch HOG descriptor of shape ``[B, N, C * n_bins]``.

    Simple per-channel HOG using 1D Sobel-style gradient kernels.
    """
    B, C, H, W = images.shape
    p = patch_size
    assert H % p == 0 and W % p == 0
    # Channel-grouped Sobel-like gradients
    kx = torch.tensor(
        [[-1.0, 0.0, 1.0]], device=images.device, dtype=images.dtype
    ).view(1, 1, 1, 3)
    ky = torch.tensor(
        [[-1.0], [0.0], [1.0]], device=images.device, dtype=images.dtype
    ).view(1, 1, 3, 1)
    kx = kx.expand(C, 1, 1, 3)
    ky = ky.expand(C, 1, 3, 1)
    gx = F.conv2d(images, kx, padding=(0, 1), groups=C)
    gy = F.conv2d(images, ky, padding=(1, 0), groups=C)
    mag = torch.sqrt(gx * gx + gy * gy + 1e-6)
    ang = torch.atan2(gy, gx) % pi  # in [0, pi)
    bin_idx = torch.clamp((ang * n_bins / pi).long(), max=n_bins - 1)  # [B, C, H, W]

    # Per-patch histograms via scatter-add. Reshape to [B, C, gh, p, gw, p].
    gh, gw = H // p, W // p
    mag_p = mag.view(B, C, gh, p, gw, p)
    bin_p = bin_idx.view(B, C, gh, p, gw, p)
    # Permute so the patch interior is last: [B, C, gh, gw, p, p]
    mag_p = mag_p.permute(0, 1, 2, 4, 3, 5).contiguous()
    bin_p = bin_p.permute(0, 1, 2, 4, 3, 5).contiguous()
    mag_flat = mag_p.view(B, C, gh * gw, p * p)
    bin_flat = bin_p.view(B, C, gh * gw, p * p)
    hist = torch.zeros(
        B, C, gh * gw, n_bins, device=images.device, dtype=mag_flat.dtype
    )
    hist.scatter_add_(-1, bin_flat, mag_flat)
    # Standardise per-patch (zero mean, unit variance over the bin dim) — the
    # MaskFeat paper does this so the prediction target is well-conditioned
    # without being L2-flattened.
    mean = hist.mean(dim=-1, keepdim=True)
    var = hist.var(dim=-1, keepdim=True)
    hist = (hist - mean) / (var + 1e-6).sqrt()
    return hist.permute(0, 2, 1, 3).reshape(B, gh * gw, C * n_bins)


def _random_mask(self, B, N, device):
    n_mask = int(round(N * self.mask_ratio))
    noise = torch.rand(B, N, device=device)
    order = noise.argsort(dim=1)
    mask = torch.zeros(B, N, device=device)
    mask.scatter_(1, order[:, :n_mask], 1.0)
    return mask


def _encode(self, images, mask):
    vit = self.encoder
    x = vit.patch_embed(images)
    m = mask.unsqueeze(-1)
    x = x * (1 - m) + self.mask_token.expand_as(x) * m
    if self.has_cls:
        cls = vit.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)
    x = x + vit.pos_embed
    x = vit.pos_drop(x)
    x = vit.blocks(x)
    x = vit.norm(x)
    if self.has_cls:
        x = x[:, 1:]
    return x


def maskfeat(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for MaskFeat masked feature prediction :cite:`wei2022masked`.

    Masked patch embeddings are replaced by a learnable mask token, the full
    sequence goes through the encoder, and a linear head regresses the
    per-patch HOG descriptor of the original image; the MSE is taken over
    masked patches only.

    Args:
        self: Module instance (automatically bound) with required attributes:

            - encoder: timm-style ViT (``patch_embed``, optional ``cls_token``,
              ``pos_embed``, ``pos_drop``, ``blocks``, ``norm``,
              ``forward_features``)
            - mask_token: Learnable ``[1, 1, D]`` token for masked patches
            - head: Linear head mapping ``D`` to ``in_channels * n_hog_bins``
            - has_cls: Whether the encoder prepends a CLS token
            - patch_size, mask_ratio, n_hog_bins: Hyperparameters
        batch: Dict with ``"image"`` (``[B, C, H, W]``) and optional ``"label"``
        stage: Training stage (``"fit"``, ``"validate"``, ...)

    Returns:
        Dictionary containing:

            - 'embedding': Mean of all encoded patch tokens (training,
              detached) or the CLS token / mean token of the plain encoder
              (evaluation)
            - 'loss': Masked HOG regression loss (training only)
            - 'predictions', 'targets', 'mask': HOG predictions, HOG targets and
              the 0/1 mask (training only)
            - 'label': Labels if present (for probes/callbacks)
    """
    out = {}
    images = batch["image"]
    B = images.shape[0]
    if not self.training:
        features = self.encoder.forward_features(images)
        cls = features[:, 0] if self.has_cls else features.mean(dim=1)
        out["embedding"] = cls
    else:
        with torch.no_grad():
            target = _hog_per_patch(
                images, patch_size=self.patch_size, n_bins=self.n_hog_bins
            )
        N = target.shape[1]
        mask = _random_mask(self, B, N, device=images.device)

        encoded = _encode(self, images, mask)
        pred = self.head(encoded)

        flat_mask = mask.bool().view(-1)
        flat_pred = pred.reshape(-1, pred.shape[-1])[flat_mask]
        flat_target = target.reshape(-1, target.shape[-1])[flat_mask]
        loss = F.mse_loss(flat_pred, flat_target)

        # Mean of all patch tokens (unmasked + masked) — using only unmasked
        # tokens biases the probe toward unmasked content, which damages it.
        embedding = encoded.mean(dim=1)

        out["loss"] = loss
        out["embedding"] = embedding.detach()
        out["predictions"] = pred
        out["targets"] = target
        out["mask"] = mask
        self.log(
            f"{stage}/loss",
            out["loss"],
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )

    if "label" in batch:
        out["label"] = batch["label"]
    return out
