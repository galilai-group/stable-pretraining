"""DINOv2 forward functions.

:func:`dinov2` is the method's algorithm (used by :class:`DINOv2`);
:func:`dinov2_hf` is the earlier HuggingFace-ViT variant, kept for
``spt.Module(forward=...)`` users.
"""

import math
from typing import Any

import torch
import torch.nn.functional as F

from stable_pretraining.methods._common import _get_views_by_prefix

__all__ = ["dinov2", "dinov2_hf"]


def dinov2(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for DINOv2 (DINO + iBOT with Sinkhorn-Knopp targets).

    The EMA teacher sees the unmasked global views; the student sees every
    global view with a random subset of patch embeddings replaced by
    ``mask_token``, plus the local views unmasked. The loss is the DINO CLS term
    over all student views and the iBOT patch term at masked positions, both
    with Sinkhorn-Knopp normalized teacher targets at a constant teacher
    temperature.

    Args:
        self: Module instance (automatically bound) with required attributes:

            - backbone: TeacherStudentWrapper around a timm ViT (built with
              ``dynamic_img_size=True`` for local crops)
            - cls_head: TeacherStudentWrapper for the CLS prototype head
            - patch_head: TeacherStudentWrapper for the patch prototype head
            - mask_token: ``nn.Parameter`` of shape ``[1, 1, embed_dim]``
            - dinov2_loss: DINOv2Loss (its ``dino_loss`` and ``ibot_loss``)
            - mask_ratio (float): Fraction of patches masked for the student
            - patch_loss_weight (float): Weight on the patch term
            - temperature_teacher (float): Teacher temperature
            - koleo_weight (float, optional): Weight on the KoLeo penalty on
              the first global view's student CLS embeddings (defaults to
              ``0.0`` when unset)
        batch: A dict of named views whose keys start with ``"global"`` or
            ``"local"`` (e.g. from MultiViewTransform) for training, or a
            single-view dict with ``"image"`` for validation.
        stage: Stage name passed by :class:`~stable_pretraining.Module`, used
            as the logging prefix.

    Returns:
        Dictionary containing:

            - 'embedding': Teacher backbone CLS features (``[n_global * B, D]``
              for multi-view batches, ``[B, D]`` for single-view batches)
            - 'loss': ``loss_cls + patch_loss_weight * loss_patch`` plus
              ``koleo_weight * loss_koleo`` when ``koleo_weight > 0``
              (training only)
            - 'loss_cls', 'loss_patch': Detached loss terms (training only)
            - 'loss_koleo': Detached KoLeo term (training only, when
              ``koleo_weight > 0``)
            - 'label': Labels if present, repeated to match 'embedding'

    Note:
        Introduced in the DINOv2 paper :cite:`oquab2024dinov2`.
        Up to stable-pretraining 0.1.8, ``spt.forward.dinov2`` was the
        HuggingFace variant now named :func:`dinov2_hf` (first global view
        masked through ``bool_masked_pos``, ``projector``/``patch_projector``
        heads, teacher temperature warmup); use that name to keep its behaviour.
        Requires :class:`~stable_pretraining.callbacks.TeacherStudentCallback`
        for the EMA teacher updates when used through
        :class:`~stable_pretraining.Module`.
    """
    out = {}
    has_cls = getattr(self.backbone.student, "cls_token", None) is not None

    global_views, local_views, _ = _get_views_by_prefix(batch)
    if global_views is None:
        # Single view: teacher CLS embedding for probes.
        if "label" in batch:
            out["label"] = batch["label"]
        with torch.no_grad():
            feats = self.backbone.forward_teacher(batch["image"])
            cls, _ = _split_cls_patches(feats, has_cls)
        out["embedding"] = cls.detach()
        return out

    if "label" in global_views[0]:
        out["label"] = torch.cat([view["label"] for view in global_views], dim=0)
    n_global = len(global_views)
    n_local = len(local_views)
    global_imgs = torch.cat([view["image"] for view in global_views], dim=0)
    B = global_views[0]["image"].shape[0]

    if not self.training:
        with torch.no_grad():
            feats = _encode(self, self.backbone.teacher, global_imgs, mask=None)
            cls, _ = _split_cls_patches(feats, has_cls)
        out["embedding"] = cls.detach()
        return out

    with torch.no_grad():
        pe = self.backbone.student.patch_embed(global_imgs[:1])
        # ``dynamic_img_size=True`` returns [B, H', W', D]; flat returns [B, N, D].
        n_patches = pe.shape[1] * pe.shape[2] if pe.ndim == 4 else pe.shape[1]
    mask = _random_mask(
        self, global_imgs.shape[0], n_patches, device=global_imgs.device
    )

    # Teacher: globals only, unmasked. Provides Sinkhorn targets for
    # both CLS and (masked) patches.
    with torch.no_grad():
        t_feats = _encode(self, self.backbone.teacher, global_imgs, mask=None)
        t_cls, t_patches = _split_cls_patches(t_feats, has_cls)
        t_cls_logits = self.cls_head.forward_teacher(t_cls).view(n_global, B, -1)
        t_patch_logits = self.patch_head.forward_teacher(t_patches.flatten(0, 1))
        t_patch_logits = t_patch_logits.view(t_patches.shape[0], t_patches.shape[1], -1)

    # Student: globals (with patch mask) → CLS + patch logits.
    s_feats_g = _encode(self, self.backbone.student, global_imgs, mask=mask)
    s_cls_g, s_patches_g = _split_cls_patches(s_feats_g, has_cls)
    s_cls_logits_g = self.cls_head.forward_student(s_cls_g).view(n_global, B, -1)
    s_patch_logits = self.patch_head.forward_student(s_patches_g.flatten(0, 1))
    s_patch_logits = s_patch_logits.view(s_patches_g.shape[0], s_patches_g.shape[1], -1)

    # Student: locals (no mask). Locals contribute *only* to the CLS
    # loss — they have a smaller spatial extent so iBOT-style patch
    # supervision doesn't apply across resolutions (matches paper).
    if n_local > 0:
        local_imgs = torch.cat([view["image"] for view in local_views], dim=0)
        s_feats_l = _encode(self, self.backbone.student, local_imgs, mask=None)
        s_cls_l, _ = _split_cls_patches(s_feats_l, has_cls)
        s_cls_logits_l = self.cls_head.forward_student(s_cls_l).view(n_local, B, -1)
        s_cls_logits = torch.cat([s_cls_logits_g, s_cls_logits_l], dim=0)
    else:
        s_cls_logits = s_cls_logits_g

    # Sinkhorn-Knopp on CLS targets
    n_cls = t_cls_logits.numel() // t_cls_logits.shape[-1]
    teacher_cls_probs = self.dinov2_loss.dino_loss.sinkhorn_knopp_teacher(
        t_cls_logits, teacher_temp=self.temperature_teacher, num_samples=n_cls
    )
    loss_cls = self.dinov2_loss.dino_loss(s_cls_logits, teacher_cls_probs)

    mask_flat = mask.bool().view(-1)
    s_patch_flat = s_patch_logits.reshape(-1, s_patch_logits.shape[-1])[mask_flat]
    t_patch_flat = t_patch_logits.reshape(-1, t_patch_logits.shape[-1])[mask_flat]
    teacher_patch_probs = self.dinov2_loss.ibot_loss.sinkhorn_knopp_teacher(
        t_patch_flat,
        teacher_temp=self.temperature_teacher,
        num_samples=t_patch_flat.shape[0],
    )
    loss_patch = self.dinov2_loss.ibot_loss(s_patch_flat, teacher_patch_probs)

    loss = loss_cls + self.patch_loss_weight * loss_patch
    koleo_weight = getattr(self, "koleo_weight", 0.0)
    if not math.isfinite(koleo_weight) or koleo_weight < 0:
        raise ValueError(
            f"koleo_weight must be a finite value >= 0, got {koleo_weight}"
        )
    if koleo_weight > 0:
        # Match DINOv3: apply KoLeo to the first global view's student CLS tokens.
        s_cls_first_global = s_cls_g.view(n_global, B, -1)[0]
        loss_koleo = _koleo_loss(s_cls_first_global)
        loss = loss + koleo_weight * loss_koleo
        out["loss_koleo"] = loss_koleo.detach()
    out["loss"] = loss
    out["loss_cls"] = loss_cls.detach()
    out["loss_patch"] = loss_patch.detach()
    out["embedding"] = t_cls.detach()
    self.log(
        f"{stage}/loss",
        out["loss"],
        on_step=True,
        on_epoch=True,
        sync_dist=True,
        prog_bar=True,
    )
    return out


def dinov2_hf(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for DINOv2 with iBOT on a HuggingFace ViT.

    DINOv2 combines two self-supervised losses:
    - DINO: CLS token distillation between global views
    - iBOT: Masked patch prediction

    Both losses use Sinkhorn-Knopp normalization for optimal transport.

    Args:
        self: Module instance (automatically bound) with required attributes:
            - backbone: TeacherStudentWrapper for feature extraction (ViT)
            - projector: TeacherStudentWrapper for CLS token projection head
            - patch_projector: TeacherStudentWrapper for patch projection head
            - dinov2_loss: DINOv2Loss instance combining DINO + iBOT
            - warmup_temperature_teacher (float): Starting teacher temperature
            - temperature_teacher (float): Final teacher temperature
            - warmup_epochs_temperature_teacher (int): Epochs to warm up temperature
            - mask_ratio (float): Ratio of patches to mask for iBOT (default: 0.3)
        batch: Either a list of view dicts (from MultiViewTransform) or
            a single dict (for validation/single-view).
            For multi-crop: First 2 views should be global crops, rest are local crops
        stage: Training stage ('train', 'val', or 'test')

    Returns:
        Dictionary containing:
            - 'embedding': Feature representations from teacher backbone
            - 'loss': Combined DINOv2 loss (DINO + iBOT)
            - 'label': Labels if present (for probes/callbacks)

    Note:
        Introduced in the DINOv2 paper :cite:`oquab2024dinov2`.
        Up to stable-pretraining 0.1.8, ``spt.forward.dinov2`` was this
        HuggingFace variant, now named ``dinov2_hf``; ``spt.forward.dinov2`` is
        now the forward function of :class:`~stable_pretraining.methods.DINOv2`
        (timm ViT, every global view masked).
        Requires TeacherStudentWrapper for backbone, projector, and patch_projector.
        Assumes first 2 views in batch are global views.

    Example:
        ::

            import stable_pretraining as spt
            from stable_pretraining.forward import dinov2_hf

            vit = spt.backbone.vit_hf(
                "google/vit-base-patch16-224", use_mask_token=True
            )
            backbone = spt.TeacherStudentWrapper(vit)
            projector = spt.TeacherStudentWrapper(spt.backbone.MLP(768, [2048], 65536))
            patch_projector = spt.TeacherStudentWrapper(
                spt.backbone.MLP(768, [2048], 65536)
            )
            module = spt.Module(
                forward=dinov2_hf,
                backbone=backbone,
                projector=projector,
                patch_projector=patch_projector,
                dinov2_loss=spt.losses.DINOv2Loss(out_dim=65536),
                warmup_temperature_teacher=0.04,
                temperature_teacher=0.07,
                warmup_epochs_temperature_teacher=30,
                mask_ratio=0.3,
                optim={"optimizer": {"type": "Adam", "lr": 5e-4}},
            )
    """
    out = {}

    # Use prefix-based view separation for DINOv2's global/local distinction
    global_views, local_views, all_views = _get_views_by_prefix(
        batch, global_prefix="global", local_prefix="local"
    )

    if all_views is not None:
        # Multi-view training
        n_global = len(global_views)
        n_local = len(local_views)
    else:
        # Single view validation
        images = batch["image"]
        if "label" in batch:
            out["label"] = batch["label"]

        with torch.no_grad():
            teacher_features = self.backbone.forward_teacher(images)
        out["embedding"] = teacher_features.last_hidden_state[:, 0].detach()
        return out

    # Multi-view processing
    batch_size = all_views[0]["image"].shape[0]

    # Concatenate labels for callbacks - only from global views for probes
    if "label" in all_views[0]:
        if self.training:
            out["label"] = torch.cat([view["label"] for view in global_views], dim=0)
        else:
            out["label"] = torch.cat([view["label"] for view in all_views], dim=0)

    if not self.training:
        # During validation, just process all views through teacher
        all_images = torch.cat([view["image"] for view in all_views], dim=0)
        with torch.no_grad():
            teacher_features = self.backbone.forward_teacher(all_images)
        out["embedding"] = teacher_features.last_hidden_state[:, 0].detach()
        return out

    # Training: separate processing for global and local views
    global_images = torch.cat([view["image"] for view in global_views], dim=0)

    # Temperature scheduling for teacher
    if (
        hasattr(self, "warmup_epochs_temperature_teacher")
        and hasattr(self, "warmup_temperature_teacher")
        and hasattr(self, "temperature_teacher")
    ):
        if self.current_epoch < self.warmup_epochs_temperature_teacher:
            progress = self.current_epoch / self.warmup_epochs_temperature_teacher
            temperature_teacher = self.warmup_temperature_teacher + progress * (
                self.temperature_teacher - self.warmup_temperature_teacher
            )
        else:
            temperature_teacher = self.temperature_teacher
    else:
        temperature_teacher = getattr(self, "temperature_teacher", 0.04)

    # Get underlying backbones (handle TeacherStudentWrapper)
    teacher_backbone = getattr(self.backbone, "teacher", self.backbone)
    student_backbone = getattr(self.backbone, "student", self.backbone)

    # ===== Extract tokens ONCE from teacher (used for both CLS and patches) =====

    with torch.no_grad():
        # Extract teacher tokens for global views
        # Support both HuggingFace ViT (returns dict with last_hidden_state) and timm ViT
        teacher_output = teacher_backbone(global_images)

        if hasattr(teacher_output, "last_hidden_state"):
            # HuggingFace ViT: output.last_hidden_state is [B, num_patches+1, hidden_size]
            teacher_cls_features = teacher_output.last_hidden_state[
                :, 0, :
            ]  # CLS token
            teacher_patches_all = teacher_output.last_hidden_state[
                :, 1:, :
            ]  # Patch tokens
        else:
            # Fallback to timm or custom ViT (assumes returns tensor [B, num_patches+1, hidden_size])
            teacher_cls_features = teacher_output[:, 0, :]
            teacher_patches_all = teacher_output[:, 1:, :]

        # Reshape CLS features for multi-view: [n_global * batch_size, dim] -> [n_global, batch_size, dim]
        teacher_cls_features = teacher_cls_features.view(n_global, batch_size, -1)

        # CLS token projection
        teacher_cls_logits = self.projector.forward_teacher(
            teacher_cls_features.view(n_global * batch_size, -1)
        )
        teacher_cls_logits = teacher_cls_logits.view(n_global, batch_size, -1)

        # Apply Sinkhorn-Knopp to CLS tokens
        flat_cls_logits = teacher_cls_logits.view(-1, teacher_cls_logits.shape[-1])
        teacher_cls_probs = self.dinov2_loss.dino_loss.sinkhorn_knopp_teacher(
            flat_cls_logits,
            teacher_temp=temperature_teacher,
            num_samples=n_global * batch_size,
        )
        teacher_cls_probs = teacher_cls_probs.view(n_global, batch_size, -1)

    # Student processes all views for CLS tokens
    student_logits_list = []

    # Process global views through student
    student_output = self.backbone.forward_student(global_images)
    if hasattr(student_output, "last_hidden_state"):
        student_cls_features = student_output.last_hidden_state[:, 0, :]
    else:
        student_cls_features = (
            student_output[:, 0, :] if student_output.ndim == 3 else student_output
        )

    student_global_cls_logits = self.projector.forward_student(student_cls_features)
    student_global_cls_logits = student_global_cls_logits.view(n_global, batch_size, -1)
    student_logits_list.append(student_global_cls_logits)

    # Process local views through student (if any)
    if n_local > 0:
        local_images = torch.cat([view["image"] for view in local_views], dim=0)
        # For HF ViT: need to pass interpolate_pos_encoding=True for different sized images
        student_local_output = self.backbone.forward_student(
            local_images, interpolate_pos_encoding=True
        )
        if hasattr(student_local_output, "last_hidden_state"):
            student_local_cls_features = student_local_output.last_hidden_state[:, 0, :]
        else:
            student_local_cls_features = (
                student_local_output[:, 0, :]
                if student_local_output.ndim == 3
                else student_local_output
            )

        student_local_cls_logits = self.projector.forward_student(
            student_local_cls_features
        )
        student_local_cls_logits = student_local_cls_logits.view(
            n_local, batch_size, -1
        )
        student_logits_list.append(student_local_cls_logits)

    # Concatenate student CLS logits along the view dimension
    student_cls_logits = torch.cat(student_logits_list, dim=0)

    # ===== Patch Processing (iBOT) =====

    if hasattr(self, "patch_projector"):
        mask_ratio = getattr(self, "mask_ratio", 0.3)

        try:
            # Process first global view only for iBOT
            first_view = global_images[:batch_size]

            with torch.no_grad():
                # Extract teacher patches from first view (already computed above)
                teacher_patches = teacher_patches_all[
                    :batch_size
                ]  # [batch_size, n_patches, dim]

                # Create random mask: True = masked, False = visible (vectorized exact-k per sample)
                B, N, C = teacher_patches.shape
                n_masked = int(N * mask_ratio)

                bool_masked_pos = torch.zeros(
                    B, N, dtype=torch.bool, device=teacher_patches.device
                )
                # Efficient: topk on random values (O(N) vs argsort O(N log N))
                _, mask_indices = torch.topk(
                    torch.rand(B, N, device=teacher_patches.device), n_masked, dim=1
                )
                bool_masked_pos.scatter_(1, mask_indices, True)

                # Extract patches that WERE masked (these are visible to teacher, masked for student)
                teacher_masked_patches = teacher_patches[
                    bool_masked_pos
                ]  # [B*n_masked, C]
                teacher_patch_logits = self.patch_projector.forward_teacher(
                    teacher_masked_patches
                )

                # Apply Sinkhorn-Knopp to masked patches
                n_masked_total = teacher_masked_patches.shape[0]
                teacher_patch_probs = self.dinov2_loss.ibot_loss.sinkhorn_knopp_teacher(
                    teacher_patch_logits,
                    teacher_temp=temperature_teacher,
                    num_samples=n_masked_total,
                )

            # Student sees MASKED input (mask tokens injected at masked positions)
            # HuggingFace ViT handles masking natively via bool_masked_pos parameter
            student_output_masked = student_backbone(
                first_view, bool_masked_pos=bool_masked_pos
            )

            if hasattr(student_output_masked, "last_hidden_state"):
                student_patches = student_output_masked.last_hidden_state[
                    :, 1:, :
                ]  # Skip CLS
            else:
                # If not HF ViT, assume it's a raw tensor
                student_patches = (
                    student_output_masked[:, 1:, :]
                    if student_output_masked.ndim == 3
                    else student_output_masked
                )

            # Extract the MASK TOKEN OUTPUTS from student (at masked positions)
            student_masked_patches = student_patches[bool_masked_pos]  # [B*n_masked, C]
            student_patch_logits = self.patch_projector.forward_student(
                student_masked_patches
            )

            if not hasattr(self, "dinov2_loss"):
                raise ValueError(
                    "dinov2 requires 'dinov2_loss' to be provided (e.g., spt.losses.DINOv2Loss()). "
                    "Pass it when constructing the Module: Module(..., dinov2_loss=spt.losses.DINOv2Loss(), ...)"
                )

            loss = self.dinov2_loss(
                student_cls_logits=student_cls_logits,
                teacher_cls_probs=teacher_cls_probs,
                student_patch_logits=student_patch_logits,
                teacher_patch_probs=teacher_patch_probs,
            )

        except (RuntimeError, TypeError) as e:
            # Backbone doesn't support HF ViT masking - provide clear error message
            raise RuntimeError(
                f"DINOv2 with iBOT (patch_projector) requires a HuggingFace ViT backbone that supports "
                f"the 'bool_masked_pos' parameter for masking. "
                f"\n\nPlease use: backbone = spt.backbone.vit_hf('tiny', use_mask_token=True)"
                f"\n\nOriginal error: {e}"
            ) from e
    else:
        # No patch_projector provided - raise error instead of falling back to DINO-only
        raise ValueError(
            "dinov2 requires 'patch_projector' for iBOT loss. "
            "Either provide a patch_projector: Module(..., patch_projector=...) "
            "or use dino instead if you only want the DINO (CLS token) loss without iBOT."
        )

    # Return flattened CLS features for callbacks (probes expect [n_global * batch_size, dim])
    out["embedding"] = teacher_cls_features.view(n_global * batch_size, -1).detach()
    out["loss"] = loss
    self.log(
        f"{stage}/loss",
        out["loss"],
        on_step=True,
        on_epoch=True,
        sync_dist=True,
        prog_bar=True,
    )

    return out


def _koleo_loss(z: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """KoLeo: -E[log(min_{j!=i} ||z_i - z_j||)]. Encourages spread."""
    if z.shape[0] < 2:
        return z.new_zeros((), dtype=torch.float32)
    # Compute in float32 with autocast off so eps=1e-8 does not underflow in fp16.
    with torch.amp.autocast(device_type=z.device.type, enabled=False):
        z = F.normalize(z.float(), dim=-1)
        sim = z @ z.T
        diag = torch.eye(z.shape[0], dtype=torch.bool, device=z.device)
        nn_sim = sim.masked_fill(diag, -1.0).max(dim=-1).values
        nn_dist = (2.0 - 2.0 * nn_sim).clamp(min=eps).sqrt()
        return -nn_dist.log().mean()


def _split_cls_patches(features: torch.Tensor, has_cls: bool):
    if features.ndim == 2:
        # Eval path: timm ViT pooled output is already CLS-like.
        return features, None
    if has_cls:
        return features[:, 0], features[:, 1:]
    return features.mean(dim=1), features


def _encode(self, vit, images, mask=None):
    x = vit.patch_embed(images)
    # With ``dynamic_img_size=True`` patch_embed returns 4D [B, H', W', D]
    # and ``_pos_embed`` *requires* 4D. For the mask substitution we
    # reshape to 3D, apply the mask, then reshape back.
    is_4d = x.ndim == 4
    if mask is not None:
        if is_4d:
            B_, H_, W_, D_ = x.shape
            x = x.reshape(B_, H_ * W_, D_)
        m = mask.unsqueeze(-1)
        x = x * (1 - m) + self.mask_token.expand_as(x) * m
        if is_4d:
            x = x.reshape(B_, H_, W_, D_)
    x = vit._pos_embed(x)
    if hasattr(vit, "patch_drop"):
        x = vit.patch_drop(x)
    if hasattr(vit, "norm_pre"):
        x = vit.norm_pre(x)
    x = vit.blocks(x)
    return vit.norm(x)


def _random_mask(self, B, N, device):
    n_mask = int(round(N * self.mask_ratio))
    noise = torch.rand(B, N, device=device)
    order = noise.argsort(dim=1)
    mask = torch.zeros(B, N, device=device)
    mask.scatter_(1, order[:, :n_mask], 1.0)
    return mask
