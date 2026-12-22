"""Data2Vec forward function."""

from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["data2vec"]


class _BlockHook:
    """Capture the output of every transformer block via forward hooks."""

    def __init__(self, blocks: nn.ModuleList):
        self.outputs: list = []
        self._handles = [b.register_forward_hook(self._hook) for b in blocks]

    def _hook(self, module, inputs, output):
        self.outputs.append(output if isinstance(output, torch.Tensor) else output[0])

    def reset(self):
        self.outputs = []

    def remove(self):
        for h in self._handles:
            h.remove()


def _patches_for_vit(self, vit: nn.Module, images: torch.Tensor) -> torch.Tensor:
    return vit.patch_embed(images)


def _encode_with_mask(
    self, vit: nn.Module, images: torch.Tensor, mask: Optional[torch.Tensor]
) -> torch.Tensor:
    x = _patches_for_vit(self, vit, images)
    if mask is not None:
        m = mask.unsqueeze(-1)
        x = x * (1 - m) + self.mask_token.expand_as(x) * m
    if hasattr(vit, "cls_token") and vit.cls_token is not None:
        cls = vit.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)
    x = x + vit.pos_embed
    x = vit.pos_drop(x)
    x = vit.blocks(x)
    x = vit.norm(x)
    if hasattr(vit, "cls_token") and vit.cls_token is not None:
        x = x[:, 1:]
    return x


def _teacher_target(self, images: torch.Tensor) -> torch.Tensor:
    """Return the EMA teacher's averaged last-K-block patch features.

    Runs the unmasked image through the EMA teacher and averages the
    last K block outputs at patch positions.

    We install + remove the hook inside this method so we never capture
    the student's forward (which would corrupt the target).
    """
    vit = self.encoder.teacher
    with torch.no_grad():
        hook = _BlockHook(vit.blocks)
        try:
            _ = _encode_with_mask(self, vit, images, mask=None)
            blocks = list(hook.outputs[-self.top_k_blocks :])
        finally:
            hook.remove()
    # Drop CLS column for each block output if present.
    cls_offset = 1 if hasattr(vit, "cls_token") and vit.cls_token is not None else 0
    cleaned = [b[:, cls_offset:] for b in blocks]
    target = torch.stack(cleaned, dim=0).mean(dim=0)
    # Per-token layer norm (paper: stability of the regression target).
    target = F.layer_norm(target, [target.shape[-1]])
    return target


def _random_mask(self, B: int, N: int, device) -> torch.Tensor:
    n_mask = int(round(N * self.mask_ratio))
    noise = torch.rand(B, N, device=device)
    order = noise.argsort(dim=1)
    mask = torch.zeros(B, N, device=device)
    mask.scatter_(1, order[:, :n_mask], 1.0)
    return mask


def data2vec(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for data2vec (vision) :cite:`baevski2022data2vec`.

    The student encodes the image with a random subset of patch tokens
    replaced by a learnable mask token; a linear regressor predicts, at masked
    positions, the EMA teacher's layer-normalised average of its top-K block
    outputs on the unmasked image (Smooth-L1 loss, ``beta=2``).

    Args:
        self: Module instance (automatically bound) with required attributes:

            - encoder: :class:`~stable_pretraining.backbone.TeacherStudentWrapper`
              around a timm-style ViT (``patch_embed``, optional ``cls_token``,
              ``pos_embed``, ``pos_drop``, ``blocks``, ``norm``)
            - mask_token: Learnable ``[1, 1, D]`` token for masked patches
            - regressor: Linear head mapping student tokens to the target dim
            - top_k_blocks, mask_ratio: Hyperparameters
        batch: Dict with ``"image"`` (``[B, C, H, W]``) and optional ``"label"``
        stage: Training stage (``"fit"``, ``"validate"``, ...)

    Returns:
        Dictionary containing:

            - 'embedding': Mean of all student patch tokens (training, detached)
              or the EMA teacher's first output token (evaluation)
            - 'loss': Masked Smooth-L1 regression loss (training only)
            - 'predictions', 'target', 'mask': Student predictions, teacher
              target and the 0/1 mask (training only)
            - 'label': Labels if present (for probes/callbacks)

    Note:
        The teacher is updated by
        :class:`~stable_pretraining.callbacks.TeacherStudentCallback`
        (added automatically by :class:`~stable_pretraining.Manager` when the
        module holds a ``TeacherStudentWrapper``).
    """
    out = {}
    images = batch["image"]
    B, _, H, W = images.shape
    if not self.training:
        with torch.no_grad():
            feats = self.encoder.forward_teacher(images)
        cls = feats[:, 0] if feats.ndim == 3 else feats
        out["embedding"] = cls.detach()
    else:
        # Build random mask in the patch grid
        vit = self.encoder.student
        with torch.no_grad():
            n_patches = _patches_for_vit(self, vit, images).shape[1]
        mask = _random_mask(self, B, n_patches, device=images.device)

        # Student encodes the masked image
        student_tokens = _encode_with_mask(self, vit, images, mask)
        predictions = self.regressor(student_tokens)

        # Teacher provides the target representation (no mask)
        target = _teacher_target(self, images)

        # Smooth-L1 loss on masked positions only
        diff = F.smooth_l1_loss(predictions, target, beta=2.0, reduction="none").mean(
            dim=-1
        )
        loss = (diff * mask).sum() / mask.sum().clamp(min=1.0)

        # Embedding for online probes: mean of all student patch tokens.
        embedding = student_tokens.mean(dim=1)

        out["loss"] = loss
        out["embedding"] = embedding.detach()
        out["predictions"] = predictions
        out["target"] = target.detach()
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
