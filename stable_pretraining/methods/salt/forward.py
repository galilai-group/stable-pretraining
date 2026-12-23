"""SALT forward function."""

from typing import Any, Tuple

import torch
import torch.nn.functional as F

from stable_pretraining.data.masking import multi_block_mask

__all__ = ["salt"]


def _generate_masks(
    self,
    grid_h: int,
    grid_w: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate multi-block masks for context and targets.

    :param grid_h: Patch grid height
    :param grid_w: Patch grid width
    :param device: Target device
    :return: (context_idx [N_ctx], target_idx [N_tgt]) — 1D index tensors
    """
    block_scales = [self.context_scale] + [self.target_scale] * self.num_targets
    aspect_ratios = [self.context_aspect_ratio] + [
        self.target_aspect_ratio
    ] * self.num_targets

    masks = multi_block_mask(
        grid_h,
        grid_w,
        block_scales=block_scales,
        aspect_ratios=aspect_ratios,
    )

    context_mask = masks[0]  # [H, W], 1=in block
    target_masks = masks[1:]

    # Make context disjoint from targets
    for t in target_masks:
        context_mask = context_mask * (1 - t)

    # Flatten and compute indices
    context_flat = context_mask.flatten().bool()
    target_flat = torch.zeros(grid_h * grid_w, dtype=torch.bool)
    for t in target_masks:
        target_flat = target_flat | t.flatten().bool()

    context_idx = context_flat.nonzero(as_tuple=True)[0].to(device)
    target_idx = target_flat.nonzero(as_tuple=True)[0].to(device)

    return context_idx, target_idx


def _encode(
    patches: torch.Tensor,
    indices: torch.Tensor,
    grid_h: int,
    grid_w: int,
    encoder: torch.nn.Module,
) -> torch.Tensor:
    """Encode patches at specified indices through an encoder.

    Handles positional embeddings and prefix tokens (CLS).

    :param patches: All patch embeddings [B, N, D]
    :param indices: Indices to encode [B, K] or [K] (will be expanded)
    :param grid_h: Patch grid height
    :param grid_w: Patch grid width
    :param encoder: MaskedEncoder instance
    :return: Encoded representations [B, num_prefix + K, D]
    """
    B, _, D = patches.shape

    # Expand 1D indices to batch dimension
    if indices.dim() == 1:
        indices = indices.unsqueeze(0).expand(B, -1)

    # Add positional embeddings to patches
    prefix_pos, patch_pos = encoder._get_pos_embed(grid_h, grid_w)
    x = patches + patch_pos.expand(B, -1, -1)

    # Gather visible patches
    x = torch.gather(x, 1, indices.unsqueeze(-1).expand(-1, -1, D))

    # Prepend prefix tokens (CLS, registers)
    prefix = encoder._get_prefix_tokens(B)
    if prefix is not None:
        if prefix_pos is not None and not encoder.no_embed_class:
            prefix = prefix + prefix_pos
        x = torch.cat([prefix, x], dim=1)

    x = encoder.vit.pos_drop(x)
    x = encoder.vit.blocks(x)
    x = encoder.vit.norm(x)
    return x


def salt(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for SALT Stage 2 :cite:`li2025rethinking`.

    Training: the frozen teacher encodes the full image, the student encodes
    the context patches only, and the predictor predicts the teacher latents
    at the target positions (L1 loss).

    Eval: the student encodes the full image; the embedding is its CLS token.

    Args:
        self: Module instance (automatically bound) with required attributes:

            - teacher: Frozen ``EvalOnly(MaskedEncoder)``
            - student: Trainable ``MaskedEncoder``
            - predictor: FlexibleTransformer predicting the teacher latents
            - embed_dim: Encoder embedding dimension
            - num_targets, context_scale, target_scale, context_aspect_ratio,
              target_aspect_ratio: Multi-block masking parameters

        batch: Dict with ``"image"`` [B, C, H, W] and optionally ``"label"``.
        stage: Training stage ('fit', 'validate', 'test' or 'predict').

    Returns:
        Dictionary containing:

            - 'embedding': Student CLS token [B, D] (detached)
            - 'loss': L1 between predicted and teacher latents (training only)
            - 'predictions', 'targets': Predicted and teacher latents at the
              target positions [B, N_tgt, D] (training only)
            - 'num_targets', 'num_context': Number of target and context
              patches (training only)
            - 'label': Labels if present (for probes/callbacks)
    """
    images = batch["image"]
    B = images.shape[0]
    out = {}
    if "label" in batch:
        out["label"] = batch["label"]

    if not self.training:
        with torch.no_grad():
            student_out = self.student(images)
        out["embedding"] = student_out.encoded[:, 0, :].detach()
        return out

    grid_h, grid_w = self.student._get_grid_size(images)
    context_idx, target_idx = _generate_masks(self, grid_h, grid_w, images.device)

    N_tgt = target_idx.shape[0]

    # === Teacher forward (frozen, full image) ===
    with torch.no_grad():
        teacher_out = self.teacher(images)
        teacher_patches = teacher_out.encoded[:, self.teacher.num_prefix_tokens :, :]
        # Gather target latents
        tgt_expand = (
            target_idx.unsqueeze(0)
            .unsqueeze(-1)
            .expand(B, -1, teacher_patches.shape[-1])
        )
        teacher_targets = torch.gather(teacher_patches, 1, tgt_expand)

    # === Student forward (context patches only) ===
    student_patches = self.student.patch_embed(images)
    encoded = _encode(student_patches, context_idx, grid_h, grid_w, self.student)
    student_context = encoded[:, self.student.num_prefix_tokens :, :]

    # === Predictor forward ===
    # Zero queries at target positions, mask_token replaces them
    queries = torch.zeros(
        B, N_tgt, self.embed_dim, device=images.device, dtype=student_context.dtype
    )
    query_mask = torch.ones(B, N_tgt, device=images.device, dtype=torch.bool)

    ctx_idx_batch = context_idx.unsqueeze(0).expand(B, -1)
    tgt_idx_batch = target_idx.unsqueeze(0).expand(B, -1)

    predictions = self.predictor(
        context=student_context,
        queries=queries,
        context_idx=ctx_idx_batch,
        query_idx=tgt_idx_batch,
        query_mask=query_mask,
    )

    # === Loss ===
    out["loss"] = F.l1_loss(predictions, teacher_targets)
    out["embedding"] = encoded[:, 0, :].detach()
    out["predictions"] = predictions
    out["targets"] = teacher_targets
    out["num_targets"] = N_tgt
    out["num_context"] = context_idx.shape[0]
    self.log(f"{stage}/loss", out["loss"], on_step=True, on_epoch=True, sync_dist=True)
    return out
