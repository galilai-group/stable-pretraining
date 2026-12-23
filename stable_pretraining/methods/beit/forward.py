"""BEiT forward function."""

from typing import Any

import torch
import torch.nn.functional as F

__all__ = ["beit"]


def _encode_with_mask(self, images: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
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


def _random_mask(self, B, N, device):
    n_mask = int(round(N * self.mask_ratio))
    noise = torch.rand(B, N, device=device)
    order = noise.argsort(dim=1)
    mask = torch.zeros(B, N, device=device)
    mask.scatter_(1, order[:, :n_mask], 1.0)
    return mask


def beit(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for BEiT masked image modeling :cite:`bao2022beit`.

    A tokenizer maps the full image to one discrete visual token per patch.
    Masked patch embeddings are replaced by a learnable mask token, the full
    sequence goes through the encoder, and a linear head predicts the visual
    token of every patch; the cross-entropy is taken over masked patches only.

    Args:
        self: Module instance (automatically bound) with required attributes:

            - encoder: timm-style ViT (``patch_embed``, optional ``cls_token``,
              ``pos_embed``, ``pos_drop``, ``blocks``, ``norm``,
              ``forward_features``)
            - mask_token: Learnable ``[1, 1, D]`` token for masked patches
            - head: Linear head mapping ``D`` to ``vocab_size`` logits
            - tokenizer: Callable ``images -> [B, N]`` int64 visual-token ids
            - has_cls: Whether the encoder prepends a CLS token
            - vocab_size, mask_ratio: Hyperparameters
        batch: Dict with ``"image"`` (``[B, C, H, W]``) and optional ``"label"``
        stage: Training stage (``"fit"``, ``"validate"``, ...)

    Returns:
        Dictionary containing:

            - 'embedding': Mean of the unmasked encoded tokens (training,
              detached) or the CLS token / mean token of the plain encoder
              (evaluation)
            - 'loss': Masked visual-token cross-entropy (training only)
            - 'logits', 'targets', 'mask': Token logits, tokenizer targets and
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
        # Tokenize the full image (no augmentation needed for token targets).
        with torch.no_grad():
            targets = self.tokenizer(images)  # [B, N]
        N = targets.shape[1]
        mask = _random_mask(self, B, N, device=images.device)

        encoded = _encode_with_mask(self, images, mask)  # [B, N, D]
        logits = self.head(encoded)  # [B, N, V]

        # Cross-entropy over masked positions only.
        flat_mask = mask.bool().view(-1)
        flat_logits = logits.reshape(-1, self.vocab_size)[flat_mask]
        flat_targets = targets.reshape(-1)[flat_mask]
        loss = F.cross_entropy(flat_logits, flat_targets)

        # Embedding for online probes: mean of unmasked encoded tokens.
        unmasked = (1 - mask).unsqueeze(-1)
        embedding = (encoded * unmasked).sum(dim=1) / unmasked.sum(dim=1).clamp(min=1.0)

        out["loss"] = loss
        out["embedding"] = embedding.detach()
        out["logits"] = logits
        out["targets"] = targets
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
