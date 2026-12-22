"""iBOT forward function."""

from typing import Any, Optional

import torch
import torch.nn as nn

from stable_pretraining.methods._common import _get_views_by_prefix

__all__ = ["ibot"]


def ibot(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for iBOT (Image BERT pre-training with Online Tokenizer).

    iBOT adds masked patch self-distillation to DINO: the EMA teacher sees the
    unmasked global views and produces CLS and patch prototype logits; the
    student sees the same views with a random subset of patch embeddings
    replaced by ``mask_token``. The CLS term is the DINO loss with classical
    centering, and the patch term matches the student's logits at masked
    positions to Sinkhorn-Knopp normalized teacher targets.

    Args:
        self: Module instance (automatically bound) with required attributes:

            - backbone: TeacherStudentWrapper around a timm ViT (``patch_embed``,
              ``cls_token``, ``pos_embed``, ``pos_drop``, ``blocks``, ``norm``)
            - cls_head: TeacherStudentWrapper for the CLS prototype head
            - patch_head: TeacherStudentWrapper for the patch prototype head
            - mask_token: ``nn.Parameter`` of shape ``[1, 1, embed_dim]``
            - dino_loss: DINOv1Loss for the CLS term
            - ibot_patch_loss: iBOTPatchLoss for the patch term
            - mask_ratio (float): Fraction of patches masked for the student
            - patch_loss_weight (float): Weight on the patch term
            - temperature_teacher_warmup (float): Starting teacher temperature
            - temperature_teacher (float): Teacher temperature after warmup
            - warmup_epochs_temperature_teacher (int): Linear warmup length
        batch: A dict of named global views (keys starting with ``"global"``,
            e.g. from MultiViewTransform) for training, or a single-view dict
            with ``"image"`` for validation. Local views are not used by iBOT.
        stage: Stage name passed by :class:`~stable_pretraining.Module`, used
            as the logging prefix.

    Returns:
        Dictionary containing:

            - 'embedding': Teacher backbone CLS features (``[n_global * B, D]``
              for multi-view batches, ``[B, D]`` for single-view batches)
            - 'loss': ``loss_cls + patch_loss_weight * loss_patch`` (training only)
            - 'loss_cls', 'loss_patch': Detached loss terms (training only)
            - 'label': Labels if present, repeated to match 'embedding'

    Note:
        Introduced in the iBOT paper :cite:`zhou2022ibot`. Requires
        :class:`~stable_pretraining.callbacks.TeacherStudentCallback` for the EMA
        teacher updates when used through :class:`~stable_pretraining.Module`.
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
    if local_views:
        raise ValueError(
            f"iBOT uses global views only, got {len(local_views)} local views"
        )

    if "label" in global_views[0]:
        out["label"] = torch.cat([view["label"] for view in global_views], dim=0)
    n_global = len(global_views)
    global_imgs = torch.cat([view["image"] for view in global_views], dim=0)
    B = global_views[0]["image"].shape[0]

    if not self.training:
        with torch.no_grad():
            feats = self.backbone.forward_teacher(global_imgs)
            cls, _ = _split_cls_patches(feats, has_cls)
        out["embedding"] = cls.detach()
        return out

    # Random patch mask for the student forward only
    with torch.no_grad():
        n_patches = self.backbone.student.patch_embed(global_imgs[:1]).shape[1]
    mask = _random_mask(
        self, global_imgs.shape[0], n_patches, device=global_imgs.device
    )

    # Teacher: unmasked
    with torch.no_grad():
        t_feats = _encode(self, self.backbone.teacher, global_imgs, None, has_cls)
        t_cls, t_patches = _split_cls_patches(t_feats, has_cls)
        t_cls_logits = self.cls_head.forward_teacher(t_cls).view(n_global, B, -1)
        t_patch_logits = self.patch_head.forward_teacher(t_patches.flatten(0, 1))
        t_patch_logits = t_patch_logits.view(t_patches.shape[0], t_patches.shape[1], -1)

    # Student: masked
    s_feats = _encode(self, self.backbone.student, global_imgs, mask, has_cls)
    s_cls, s_patches = _split_cls_patches(s_feats, has_cls)
    s_cls_logits = self.cls_head.forward_student(s_cls).view(n_global, B, -1)
    s_patch_logits = self.patch_head.forward_student(s_patches.flatten(0, 1))
    s_patch_logits = s_patch_logits.view(s_patches.shape[0], s_patches.shape[1], -1)

    teacher_temp = _teacher_temperature(self)
    teacher_probs = self.dino_loss.softmax_center_teacher(
        t_cls_logits, teacher_temp=teacher_temp
    )
    loss_cls = self.dino_loss(s_cls_logits, teacher_probs)
    self.dino_loss.update_center(t_cls_logits)

    # iBOT patch loss: select masked positions on a per-image basis,
    # then run Sinkhorn-Knopp on the teacher targets.
    mask_flat = mask.bool().view(-1)  # [n_imgs * N]
    s_patch_flat = s_patch_logits.reshape(-1, s_patch_logits.shape[-1])[mask_flat]
    t_patch_flat = t_patch_logits.reshape(-1, t_patch_logits.shape[-1])[mask_flat]
    teacher_patch_probs = self.ibot_patch_loss.sinkhorn_knopp_teacher(
        t_patch_flat,
        teacher_temp=teacher_temp,
        num_samples=t_patch_flat.shape[0],
    )
    loss_patch = self.ibot_patch_loss(s_patch_flat, teacher_patch_probs)
    loss = loss_cls + self.patch_loss_weight * loss_patch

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


def _split_cls_patches(features: torch.Tensor, has_cls: bool):
    # Eval path: timm ViTs return the pooled [B, D] tensor — already CLS-like.
    if features.ndim == 2:
        return features, None
    if features.ndim != 3:
        raise ValueError(f"Expected sequence output, got {tuple(features.shape)}")
    if has_cls:
        return features[:, 0], features[:, 1:]
    # No CLS; use mean as a stand-in CLS for downstream consumers
    return features.mean(dim=1), features


def _teacher_temperature(self) -> float:
    epoch = int(self.current_epoch) if hasattr(self, "current_epoch") else 0
    warmup = self.warmup_epochs_temperature_teacher
    if epoch >= warmup:
        return self.temperature_teacher
    progress = epoch / max(warmup, 1)
    return self.temperature_teacher_warmup + progress * (
        self.temperature_teacher - self.temperature_teacher_warmup
    )


def _encode(
    self,
    vit: nn.Module,
    images: torch.Tensor,
    mask: Optional[torch.Tensor],
    has_cls: bool,
) -> torch.Tensor:
    """Patch-embed → optionally substitute mask tokens → blocks → norm."""
    x = vit.patch_embed(images)
    if mask is not None:
        m = mask.unsqueeze(-1)
        x = x * (1 - m) + self.mask_token.expand_as(x) * m
    if has_cls:
        cls = vit.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)
    x = x + vit.pos_embed
    x = vit.pos_drop(x)
    x = vit.blocks(x)
    return vit.norm(x)


def _random_mask(self, B: int, N: int, device) -> torch.Tensor:
    n_mask = int(round(N * self.mask_ratio))
    noise = torch.rand(B, N, device=device)
    order = noise.argsort(dim=1)
    mask = torch.zeros(B, N, device=device)
    mask.scatter_(1, order[:, :n_mask], 1.0)
    return mask
