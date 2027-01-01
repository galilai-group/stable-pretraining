"""IWM forward function."""

from typing import Any

import torch

__all__ = ["iwm"]


def _iwm_encode(
    patches: torch.Tensor,
    indices: torch.Tensor,
    grid_h: int,
    grid_w: int,
    encoder: torch.nn.Module,
) -> torch.Tensor:
    """Encode the patches at ``indices`` through a ``MaskedEncoder``.

    Args:
        patches: All patch embeddings [B, N, D]
        indices: Indices of the patches to encode [B, K]
        grid_h: Patch grid height
        grid_w: Patch grid width
        encoder: Student or teacher ``MaskedEncoder``

    Returns:
        Encoded representations [B, K, D]
    """
    B, _, D = patches.shape
    # patch -> posemb -> mask -> block -> norm
    _, pos = encoder._get_pos_embed(grid_h, grid_w)
    x = patches + pos.expand(B, -1, -1)
    x = torch.gather(x, 1, indices.unsqueeze(-1).expand(-1, -1, D))
    x = encoder.vit.pos_drop(x)
    x = encoder.vit.blocks(x)
    return encoder.vit.norm(x)


def iwm(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for IWM (Image World Models).

    IWM extends I-JEPA so the predictor learns to apply photometric
    transformations in latent space: from the visible patches of a masked,
    corrupted source view, it predicts the EMA teacher's representation of a
    target view at the masked positions, conditioned on the action mapping the
    source to the target. The loss is the mean squared error to the
    layer-normed teacher representation.

    Args:
        self: Module instance with required attributes:

            - encoder: TeacherStudentWrapper around a MaskedEncoder
            - predictor: FlexibleTransformer whose mask tokens are conditioned
              on the action through ``query_cond_net``
            - masking: IJEPAMasking sampling the masked blocks
            - embed_dim: Encoder embedding dimension

        batch: Either ``{"source": view, "target": view, "action": [B, A]}``
            (from MultiViewTransform followed by IWMAction) for training, or a
            single dict with ``"image"`` (for validation/single-view). A
            single view, or any batch in eval mode, is only embedded (the
            source view of a source/target batch).
        stage: Training stage ('fit', 'validate', 'test' or 'predict')

    Returns:
        Dictionary containing:

            - 'embedding': Mean-pooled student patch features [B, D], of the
              target view during training and of ``"image"`` otherwise
            - 'loss': MSE between predictions and targets (during training)
            - 'predictions', 'targets': Predicted and teacher representations
              at the masked positions [B, N_tgt, D] (during training)
            - 'label': Labels if present (for probes/callbacks)

    Note:
        Introduced in the IWM paper :cite:`garrido2024learning`.

    Example:
        ::

            from stable_pretraining.methods import IWM

            # IWM wires the required attributes and calls this function
            model = IWM("vit_small_patch16_224")
            batch = {
                "source": {"image": source},
                "target": {"image": target},
                "action": action,
            }
            out = model(batch, stage="fit")
            out["loss"].backward()
    """
    out = {}
    view = batch["source"] if "source" in batch else batch
    if "label" in view:
        out["label"] = view["label"]

    if not self.training or "source" not in batch:
        out["embedding"] = _iwm_embed(self, view["image"])
        return out

    out.update(
        _iwm_step(self, view["image"], batch["target"]["image"], batch["action"])
    )
    self.log(f"{stage}/loss", out["loss"], on_step=True, on_epoch=True, sync_dist=True)
    return out


def _iwm_all_idx(images: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
    """Indices of every patch, [B, grid_h * grid_w]."""
    idx = torch.arange(grid_h * grid_w, device=images.device)
    return idx.unsqueeze(0).expand(images.shape[0], -1)


def _iwm_embed(self, images: torch.Tensor) -> torch.Tensor:
    """Mean-pooled student features of all patches of ``images``, [B, D].

    Args:
        self: Module with an IWM ``encoder`` (see :func:`iwm`)
        images: Input images [B, C, H, W]

    Returns:
        Detached embedding [B, D]
    """
    student = self.encoder.student
    grid_h, grid_w = student._get_grid_size(images)
    with torch.no_grad():
        embedding = _iwm_encode(
            student.patch_embed(images),
            _iwm_all_idx(images, grid_h, grid_w),
            grid_h,
            grid_w,
            student,
        )
    return embedding.mean(dim=1)


def _iwm_step(
    self, source: torch.Tensor, target: torch.Tensor, action: torch.Tensor
) -> dict[str, torch.Tensor]:
    """One IWM training step on image tensors, without logging.

    Args:
        self: Module with the attributes listed in :func:`iwm`
        source: Source view images [B, C, H, W]
        target: Target view images [B, C, H, W]
        action: Action mapping the source to the target [B, A]

    Returns:
        Dictionary with ``"loss"``, ``"embedding"`` [B, D] (student features of
        the target view), ``"predictions"`` and ``"targets"`` [B, N_tgt, D]
    """
    student = self.encoder.student
    B = source.shape[0]
    grid_h, grid_w = student._get_grid_size(source)
    all_idx = _iwm_all_idx(source, grid_h, grid_w)
    patches = student.patch_embed(source)

    mask_out = self.masking(patches, grid_h, grid_w)
    context = _iwm_encode(patches, mask_out.context_idx, grid_h, grid_w, student)

    with torch.no_grad():
        # Teacher: full forward on the target, then select masked positions
        teacher = self.encoder.teacher
        teacher_full = _iwm_encode(
            teacher.patch_embed(target), all_idx, grid_h, grid_w, teacher
        )
        teacher_full = torch.nn.functional.layer_norm(
            teacher_full, [teacher_full.size(-1)]
        )  # extra norm on targets, as in I-JEPA
        D = teacher_full.size(-1)
        targets = torch.gather(
            teacher_full, 1, mask_out.target_idx.unsqueeze(-1).expand(-1, -1, D)
        )

        # Embedding: the target view, which has no destructive augmentations
        embedding = _iwm_encode(
            student.patch_embed(target), all_idx, grid_h, grid_w, student
        )

    N_tgt = mask_out.target_idx.shape[1]
    queries = torch.zeros(
        B, N_tgt, self.embed_dim, device=source.device, dtype=context.dtype
    )
    query_mask = torch.ones(B, N_tgt, device=source.device, dtype=torch.bool)
    predictions = self.predictor(
        context=context,
        queries=queries,
        context_idx=mask_out.context_idx,
        query_idx=mask_out.target_idx,
        query_mask=query_mask,
        query_cond=action,
    )

    # Squared L2 of the paper, averaged over masked patches as in I-JEPA
    return {
        "loss": torch.nn.functional.mse_loss(predictions, targets),
        "embedding": embedding.mean(dim=1),
        "predictions": predictions,
        "targets": targets,
    }
