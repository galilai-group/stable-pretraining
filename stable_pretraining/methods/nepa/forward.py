"""NEPA forward function."""

from typing import Any, Tuple

import torch
import torch.nn.functional as F

__all__ = ["nepa"]


def _get_grid_size(self, images: torch.Tensor) -> Tuple[int, int]:
    H, W = images.shape[-2:]
    return H // self.patch_size, W // self.patch_size


def _get_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
    return torch.triu(
        torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=1
    )


def nepa(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for NEPA (Next-Embedding Predictive Autoregression) :cite:`xu2025next`.

    Patch embeddings go through a transformer with a causal attention mask; the
    output at position ``i`` predicts the (detached) input patch embedding at
    position ``i + 1`` with a negative cosine similarity loss. In evaluation the
    transformer runs without the causal mask.

    Args:
        self: Module instance (automatically bound) with required attributes:

            - patch_embed: Patch embedding (e.g. ``timm.layers.PatchEmbed``)
            - pos_drop: Dropout after the (optional) positional embedding
            - blocks: Transformer blocks called as
              ``blk(x, attn_mask=..., grid_size=...)``
            - norm: Final normalisation layer
            - patch_size: Patch side length
            - pos_embed (optional): Additive ``[1, N, D]`` positional embedding,
              ``None`` or absent when the blocks use RoPE
        batch: Dict with ``"image"`` (``[B, C, H, W]``) and optional ``"label"``
        stage: Training stage (``"fit"``, ``"validate"``, ...)

    Returns:
        Dictionary containing:

            - 'embedding': Last output token ``[B, D]`` (detached in training),
              as used by ``NEPA.get_classifier_features``
            - 'embeddings': All output tokens ``[B, N, D]``
            - 'grid_size': Patch grid ``(H // patch_size, W // patch_size)``
            - 'loss': Next-embedding negative cosine similarity (training only)
            - 'label': Labels if present (for probes/callbacks)
    """
    out = {}
    images = batch["image"]
    grid_size = _get_grid_size(self, images)

    input_embed = self.patch_embed(images)
    # ``pos_embed`` is a None buffer with RoPE; spt.Module users may omit it.
    pos_embed = getattr(self, "pos_embed", None)
    if pos_embed is not None:
        input_embed = input_embed + pos_embed
    x = self.pos_drop(input_embed)

    attn_mask = _get_causal_mask(self, x.shape[1], x.device) if self.training else None
    for blk in self.blocks:
        x = blk(x, attn_mask=attn_mask, grid_size=grid_size)

    pred_embed = self.norm(x)

    if self.training:
        target = input_embed.detach()
        pred = F.normalize(pred_embed[:, :-1], dim=-1)
        target = F.normalize(target[:, 1:], dim=-1)
        loss = -(pred * target).sum(dim=-1).mean()
        out["loss"] = loss
        out["embedding"] = pred_embed[:, -1].detach()
        self.log(
            f"{stage}/loss",
            out["loss"],
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )
    else:
        out["embedding"] = pred_embed[:, -1]
    out["embeddings"] = pred_embed
    out["grid_size"] = grid_size

    if "label" in batch:
        out["label"] = batch["label"]
    return out
