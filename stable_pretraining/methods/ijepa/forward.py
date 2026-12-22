"""I-JEPA forward function."""

from typing import Any

import torch
import torch.nn.functional as F

__all__ = ["ijepa"]


def _encode(
    patches: torch.Tensor,
    indices: torch.Tensor,
    grid_h: int,
    grid_w: int,
    encoder: torch.nn.Module,
) -> torch.Tensor:
    """Encode patches at specified indices.

    :param patches: All patch embeddings [B, N, D]
    :param indices: Indices to encode [B, K]
    :param grid_h: Patch grid height
    :param grid_w: Patch grid width
    :param encoder: Encoder to use (student or teacher)
    :return: Encoded representations [B, K, D]
    """
    B, _, D = patches.shape
    # patch -> posemb -> mask -> block -> norm
    _, pos = encoder._get_pos_embed(grid_h, grid_w)
    x = patches + pos.expand(B, -1, -1)
    x = torch.gather(x, 1, indices.unsqueeze(-1).expand(-1, -1, D))
    x = encoder.vit.pos_drop(x)
    x = encoder.vit.blocks(x)
    return encoder.vit.norm(x)


def ijepa(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for I-JEPA :cite:`assran2023self`.

    In training mode:
        - Samples target blocks and context region via ``self.masking``
        - Encodes context through the student, the full image through the
          teacher (EMA), and selects the layer-normed teacher targets
        - Predicts target representations from context
        - Returns the smooth L1 loss between predictions and targets

    In eval mode there is no masking: all patches go through the student.

    Args:
        self: Module instance (automatically bound) with required attributes:

            - encoder: TeacherStudentWrapper around a MaskedEncoder
            - predictor: FlexibleTransformer predicting target representations
            - masking: IJEPAMasking sampling target blocks and the context
            - embed_dim: Encoder embedding dimension
            - embedding_source (optional): ``"teacher"`` (default) or
              ``"student"``, the encoder whose patch features give the
              training-mode embedding

        batch: Dict with ``"image"`` [B, C, H, W] and optionally ``"label"``.
            An ``"embedding_source"`` entry overrides ``self.embedding_source``.
        stage: Training stage ('fit', 'validate', 'test' or 'predict').

    Returns:
        Dictionary containing:

            - 'embedding': Mean-pooled patch features [B, D] (detached), of the
              teacher (or student, see ``embedding_source``) in training and of
              the student in eval mode
            - 'patch_embedding': The patch features before pooling [B, N, D]
            - 'loss': Smooth L1 between predictions and targets (training only)
            - 'predictions', 'targets': Predicted and teacher representations
              at the target positions [B, N_tgt, D] (training only)
            - 'num_targets', 'num_context': Number of target and context
              patches (training only)
            - 'label': Labels if present (for probes/callbacks)

    Note:
        Use :class:`~stable_pretraining.callbacks.TeacherStudentCallback` to
        update the teacher.
    """
    images = batch["image"]
    embedding_source = batch.get(
        "embedding_source", getattr(self, "embedding_source", "teacher")
    )
    if embedding_source not in ("teacher", "student"):
        raise ValueError(
            f"embedding_source must be 'teacher' or 'student', got '{embedding_source}'"
        )

    B = images.shape[0]
    grid_h, grid_w = self.encoder.student._get_grid_size(images)
    student_patches = self.encoder.student.patch_embed(images)
    teacher_patches = self.encoder.teacher.patch_embed(images)

    # Apply masking (returns all patches as context in eval mode)
    mask_out = self.masking(student_patches, grid_h, grid_w)

    out = {}
    if self.training:
        # Context: student sees only context patches
        context = _encode(
            student_patches,
            mask_out.context_idx,
            grid_h,
            grid_w,
            self.encoder.student,
        )

        with torch.no_grad():
            # Teacher: full forward with ALL patches visible, then select targets
            all_idx = (
                torch.arange(grid_h * grid_w, device=images.device)
                .unsqueeze(0)
                .expand(B, -1)
            )

            teacher_full = _encode(
                teacher_patches, all_idx, grid_h, grid_w, self.encoder.teacher
            )  # teacher's vit.norm already applied

            teacher_full_normed = F.layer_norm(
                teacher_full,
                [teacher_full.size(-1)],
                weight=None,
                bias=None,  # extra norm but affine as per paper
            )
            # Select target patches from the full encoding
            D = teacher_full.size(-1)
            targets = torch.gather(
                teacher_full_normed,
                1,
                mask_out.target_idx.unsqueeze(-1).expand(-1, -1, D),
            )

            # Embedding: reuse teacher_full (unnormed, full sequence) for the probe
            if embedding_source == "teacher":
                embedding = teacher_full
            else:
                embedding = _encode(
                    student_patches, all_idx, grid_h, grid_w, self.encoder.student
                )

        # Predict target representations via joint self-attention on [context + mask tokens]
        N_tgt = mask_out.target_idx.shape[1]
        # Create dummy queries and just mask them all out
        queries = torch.zeros(
            B, N_tgt, self.embed_dim, device=images.device, dtype=context.dtype
        )
        query_mask = torch.ones(B, N_tgt, device=images.device, dtype=torch.bool)
        predictions = self.predictor(
            context=context,
            queries=queries,
            context_idx=mask_out.context_idx,
            query_idx=mask_out.target_idx,
            query_mask=query_mask,
        )

        out["loss"] = F.smooth_l1_loss(predictions, targets, beta=1.0)
        out["predictions"] = predictions
        out["targets"] = targets
        out["num_targets"] = mask_out.target_idx.shape[1]
        out["num_context"] = mask_out.context_idx.shape[1]
        self.log(
            f"{stage}/loss", out["loss"], on_step=True, on_epoch=True, sync_dist=True
        )
    else:
        # Eval: encode all patches through student
        with torch.no_grad():
            embedding = _encode(
                student_patches,
                mask_out.context_idx,
                grid_h,
                grid_w,
                self.encoder.student,
            )

    out["embedding"] = embedding.mean(dim=1)
    out["patch_embedding"] = embedding
    if "label" in batch:
        out["label"] = batch["label"]
    return out
