"""SimMIM forward function."""

from typing import Any

import torch
import torch.nn.functional as F

from stable_pretraining.backbone import patchify

__all__ = ["simmim"]


def _random_mask(self, B: int, N: int, device) -> torch.Tensor:
    """Sample a 0/1 mask per (batch, patch) with given mask_ratio."""
    n_mask = int(round(N * self.mask_ratio))
    noise = torch.rand(B, N, device=device)
    order = noise.argsort(dim=1)
    mask = torch.zeros(B, N, device=device)
    mask.scatter_(1, order[:, :n_mask], 1.0)
    return mask  # 1 = masked


def _encode_with_mask(self, images: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Patch-embed, replace masked tokens, then run encoder blocks.

    Works with timm ViTs that expose ``patch_embed``, ``cls_token`` (optional),
    ``pos_embed``, ``blocks``, ``norm``.
    """
    vit = self.encoder
    B = images.shape[0]
    x = vit.patch_embed(images)  # [B, N, D]
    # Replace masked positions with mask_token
    m = mask.unsqueeze(-1)  # [B, N, 1]
    x = x * (1 - m) + self.mask_token.expand_as(x) * m
    # Add CLS token if the model uses one
    if hasattr(vit, "cls_token") and vit.cls_token is not None:
        cls = vit.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
    # Positional embedding
    x = x + vit.pos_embed
    x = vit.pos_drop(x)
    x = vit.blocks(x)
    x = vit.norm(x)
    # Drop CLS for patch reconstruction
    if hasattr(vit, "cls_token") and vit.cls_token is not None:
        x = x[:, 1:]
    return x


def simmim(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for SimMIM masked image modeling :cite:`xie2022simmim`.

    Masked patch tokens are replaced by a learnable mask token, the full token
    sequence goes through the encoder, and a linear decoder regresses the raw
    pixels of every patch; the L1 loss is averaged over masked patches only.

    Args:
        self: Module instance (automatically bound) with required attributes:

            - encoder: timm-style ViT (``patch_embed``, optional ``cls_token``,
              ``pos_embed``, ``pos_drop``, ``blocks``, ``norm``)
            - mask_token: Learnable ``[1, 1, D]`` token for masked patches
            - decoder: Linear head mapping ``D`` to ``patch_size**2 * in_channels``
            - patch_size, mask_ratio, in_channels, image_size: Hyperparameters
        batch: Dict with ``"image"`` (``[B, C, H, W]``) and optional ``"label"``
        stage: Training stage (``"fit"``, ``"validate"``, ...)

    Returns:
        Dictionary containing:

            - 'embedding': Mean of all encoded patch tokens (training, detached)
              or the encoder's first output token (evaluation)
            - 'loss': Masked L1 reconstruction loss (training only)
            - 'predictions', 'mask': Pixel predictions and the 0/1 mask (training only)
            - 'label': Labels if present (for probes/callbacks)
    """
    out = {}
    images = batch["image"]
    B = images.shape[0]
    H = W = self.image_size
    p = self.patch_size
    N = (H // p) * (W // p)

    if not self.training:
        # Plain encoding for downstream tasks
        features = self.encoder.forward_features(images)
        cls = features[:, 0] if features.ndim == 3 else features
        out["embedding"] = cls
    else:
        mask = _random_mask(self, B, N, device=images.device)
        encoded = _encode_with_mask(self, images, mask)  # [B, N, D]
        pred_pixels = self.decoder(encoded)  # [B, N, P]

        target = patchify(images, patch_size=(self.in_channels, p, p))  # [B, N, C*p*p]

        loss_per = F.l1_loss(pred_pixels, target, reduction="none").mean(
            dim=-1
        )  # [B, N]
        loss = (loss_per * mask).sum() / mask.sum().clamp(min=1.0)

        # Embedding for probes: mean of *all* patch tokens.
        embedding = encoded.mean(dim=1)

        out["loss"] = loss
        out["embedding"] = embedding.detach()
        out["predictions"] = pred_pixels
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
