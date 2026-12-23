"""iGPT forward function (AIM-style next-patch regression)."""

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from stable_pretraining.backbone import patchify

__all__ = ["igpt"]


def _causal_mask(N: int, device) -> torch.Tensor:
    """Boolean upper-triangular mask of shape [N, N] (True = block)."""
    return torch.triu(torch.ones(N, N, dtype=torch.bool, device=device), diagonal=1)


def _causal_forward_features(self, images: torch.Tensor) -> torch.Tensor:
    """Run the encoder with a causal mask over patch tokens.

    We bypass ``forward_features`` so we can pass an attention mask
    through. Compatible with the standard timm ``Attention`` module
    which accepts ``attn_mask`` via PyTorch's ``F.scaled_dot_product_attention``
    (timm 1.x).
    """
    vit = self.encoder
    B = images.shape[0]
    x = vit.patch_embed(images)
    if self.has_cls:
        cls = vit.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
    x = x + vit.pos_embed
    x = vit.pos_drop(x)

    N = x.shape[1]
    # The preset caches masks per length; a plain spt.Module has no cache.
    cache = getattr(self, "_mask_cache", None)
    if cache is None:
        mask = _causal_mask(N, x.device)
    else:
        if N not in cache or cache[N].device != x.device:
            cache[N] = _causal_mask(N, x.device)
        mask = cache[N]

    # timm Block.forward accepts ``attn_mask`` keyword in recent versions;
    # fall back to manually patching each block's Attention if not supported.
    for block in vit.blocks:
        try:
            # timm/SDPA boolean masks use True for allowed attention.
            x = block(x, attn_mask=~mask)
        except TypeError:
            # Older timm: monkey-patch attention call.
            x = _block_with_mask(block, x, mask)
    x = vit.norm(x)
    return x


def _block_with_mask(
    block: nn.Module, x: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Apply a transformer block with a causal mask (manual MHA)."""
    attn = block.attn
    B, N, C = x.shape
    h = attn.num_heads
    qkv = attn.qkv(block.norm1(x))
    qkv = qkv.reshape(B, N, 3, h, C // h).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    a = F.scaled_dot_product_attention(q, k, v, attn_mask=~mask)
    a = a.transpose(1, 2).reshape(B, N, C)
    a = attn.proj_drop(attn.proj(a))
    x = x + a
    x = x + block.mlp(block.norm2(x))
    return x


def igpt(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for autoregressive image modeling :cite:`elnouby2024scalable`.

    The encoder runs with a causal attention mask over patch tokens (raster
    order); a linear head at position ``i`` regresses the per-patch normalised
    pixels of patch ``i + 1`` with an MSE loss (AIM-style iGPT).

    Args:
        self: Module instance (automatically bound) with required attributes:

            - encoder: timm-style ViT (``patch_embed``, optional ``cls_token``,
              ``pos_embed``, ``pos_drop``, ``blocks``, ``norm``,
              ``forward_features``)
            - head: Linear head mapping ``D`` to ``patch_size**2 * in_channels``
            - has_cls: Whether the encoder prepends a CLS token
            - patch_size, in_channels: Hyperparameters
        batch: Dict with ``"image"`` (``[B, C, H, W]``) and optional ``"label"``
        stage: Training stage (``"fit"``, ``"validate"``, ...)

    Returns:
        Dictionary containing:

            - 'embedding': Mean of the causally encoded patch tokens (training,
              detached) or the CLS token / mean token of the plain
              (non-causal) encoder (evaluation)
            - 'loss': Next-patch pixel regression loss (training only)
            - 'predictions': Next-patch pixel predictions (training only)
            - 'label': Labels if present (for probes/callbacks)
    """
    out = {}
    images = batch["image"]
    B, C, H, W = images.shape
    if not self.training:
        features = self.encoder.forward_features(images)
        cls = features[:, 0] if self.has_cls else features.mean(dim=1)
        out["embedding"] = cls
    else:
        encoded = _causal_forward_features(self, images)  # [B, N(+1), D]
        # Drop CLS column for prediction alignment.
        if self.has_cls:
            encoded_patches = encoded[:, 1:]
        else:
            encoded_patches = encoded
        # Predict next-patch pixels: position i predicts patch i+1.
        pred_pixels = self.head(encoded_patches[:, :-1])  # [B, N-1, P]

        # Targets are patch i+1's flat pixel values.
        targets = patchify(images, (self.in_channels, self.patch_size, self.patch_size))
        # Per-patch normalisation (helps training stability, like MAE).
        mean = targets.mean(dim=-1, keepdim=True)
        var = targets.var(dim=-1, keepdim=True)
        targets = (targets - mean) / (var + 1e-6).sqrt()
        targets = targets[:, 1:]  # shift so target at position i is patch i+1

        loss = F.mse_loss(pred_pixels, targets)

        # Embedding for probes: mean over patch tokens.
        embedding = encoded_patches.mean(dim=1).detach()

        out["loss"] = loss
        out["embedding"] = embedding
        out["predictions"] = pred_pixels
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
