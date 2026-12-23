"""DINOv3 forward function."""

from typing import Any

import torch
import torch.nn.functional as F

from stable_pretraining.methods._common import _get_views_by_prefix

__all__ = ["dinov3"]


def dinov3(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for DINOv3 (DINOv2 + register tokens + KoLeo).

    The EMA teacher sees the unmasked global views; the student sees the global
    views with a random subset of patch embeddings replaced by ``mask_token``,
    plus the local views unmasked. Learnable register tokens are inserted
    between the CLS token and the patches. The loss is the DINOv2 CLS term and
    the iBOT patch term (both with Sinkhorn-Knopp teacher targets) plus a KoLeo
    penalty on the student CLS embeddings of the first global view.

    Args:
        self: Module instance (automatically bound) with required attributes:

            - backbone: TeacherStudentWrapper around a timm ViT that carries a
              ``register_tokens`` parameter of shape ``[1, n_registers, D]``
            - cls_head: TeacherStudentWrapper for the CLS prototype head
            - patch_head: TeacherStudentWrapper for the patch prototype head
            - mask_token: ``nn.Parameter`` of shape ``[1, 1, embed_dim]``
            - dinov2_loss: DINOv2Loss (its ``dino_loss`` and ``ibot_loss``)
            - n_register_tokens (int): Number of register tokens
            - mask_ratio (float): Fraction of patches masked for the student
            - patch_loss_weight (float): Weight on the patch term
            - koleo_weight (float): Weight on the KoLeo term
            - temperature_teacher (float): Teacher temperature
        batch: A dict of named views whose keys start with ``"global"`` or
            ``"local"`` (e.g. from MultiViewTransform) for training, or a
            single-view dict with ``"image"`` for validation.
        stage: Stage name passed by :class:`~stable_pretraining.Module`, used
            as the logging prefix.

    Returns:
        Dictionary containing:

            - 'embedding': Teacher backbone CLS features (``[n_global * B, D]``
              for multi-view batches, ``[B, D]`` for single-view batches)
            - 'loss': ``loss_cls + patch_loss_weight * loss_patch
              + koleo_weight * loss_koleo`` (training only)
            - 'loss_cls', 'loss_patch', 'loss_koleo': Detached loss terms
            - 'label': Labels if present, repeated to match 'embedding'

    Note:
        Introduced in the DINOv3 report :cite:`simeoni2025dinov3`; register
        tokens come from Darcet et al. (ICLR 2024). Requires
        :class:`~stable_pretraining.callbacks.TeacherStudentCallback` for the EMA
        teacher updates when used through :class:`~stable_pretraining.Module`.
    """
    out = {}
    n_special = 1 + self.n_register_tokens

    global_views, local_views, _ = _get_views_by_prefix(batch)
    if global_views is None:
        # Single view: teacher CLS embedding for probes.
        if "label" in batch:
            out["label"] = batch["label"]
        with torch.no_grad():
            feats = _encode(self, self.backbone.teacher, batch["image"], mask=None)
            cls, _ = _split_cls_patches(feats, n_special)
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
            cls, _ = _split_cls_patches(feats, n_special)
        out["embedding"] = cls.detach()
        return out

    with torch.no_grad():
        pe = self.backbone.student.patch_embed(global_imgs[:1])
        n_patches = pe.shape[1] * pe.shape[2] if pe.ndim == 4 else pe.shape[1]
    mask = _random_mask(
        self, global_imgs.shape[0], n_patches, device=global_imgs.device
    )

    with torch.no_grad():
        t_feats = _encode(self, self.backbone.teacher, global_imgs, mask=None)
        t_cls, t_patches = _split_cls_patches(t_feats, n_special)
        t_cls_logits = self.cls_head.forward_teacher(t_cls).view(n_global, B, -1)
        t_patch_logits = self.patch_head.forward_teacher(t_patches.flatten(0, 1))
        t_patch_logits = t_patch_logits.view(t_patches.shape[0], t_patches.shape[1], -1)

    # Student globals (with patch mask) → CLS + patch logits.
    s_feats_g = _encode(self, self.backbone.student, global_imgs, mask=mask)
    s_cls_g, s_patches_g = _split_cls_patches(s_feats_g, n_special)
    s_cls_logits_g = self.cls_head.forward_student(s_cls_g).view(n_global, B, -1)
    s_patch_logits = self.patch_head.forward_student(s_patches_g.flatten(0, 1))
    s_patch_logits = s_patch_logits.view(s_patches_g.shape[0], s_patches_g.shape[1], -1)

    # Student locals contribute only to the CLS-level Sinkhorn loss.
    if n_local > 0:
        local_imgs = torch.cat([view["image"] for view in local_views], dim=0)
        s_feats_l = _encode(self, self.backbone.student, local_imgs, mask=None)
        s_cls_l, _ = _split_cls_patches(s_feats_l, n_special)
        s_cls_logits_l = self.cls_head.forward_student(s_cls_l).view(n_local, B, -1)
        s_cls_logits = torch.cat([s_cls_logits_g, s_cls_logits_l], dim=0)
    else:
        s_cls_logits = s_cls_logits_g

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

    # KoLeo on student CLS features (single set, B samples).
    # KoLeo on the *first global* student CLS embedding only — locals
    # are smaller crops and don't have the right semantics for it.
    s_cls_first_global = s_cls_g.view(n_global, B, -1)[0]
    loss_koleo = _koleo_loss(s_cls_first_global)

    loss = (
        loss_cls + self.patch_loss_weight * loss_patch + self.koleo_weight * loss_koleo
    )
    out["loss"] = loss
    out["loss_cls"] = loss_cls.detach()
    out["loss_patch"] = loss_patch.detach()
    out["loss_koleo"] = loss_koleo.detach()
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


def _split_cls_patches(features: torch.Tensor, n_special: int):
    """Split features into (CLS, patches), discarding any extra register tokens.

    ``n_special`` = 1 (CLS) + n_registers. The first column is CLS; the next
    ``n_registers`` columns are registers (dropped); the rest are patches.
    """
    if features.ndim == 2:
        return features, None
    cls = features[:, 0]
    patches = features[:, n_special:]
    return cls, patches


def _koleo_loss(z: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """KoLeo: -E[log(min_{j!=i} ||z_i - z_j||)]. Encourages spread."""
    z = F.normalize(z, dim=-1)
    sim = z @ z.T
    sim.fill_diagonal_(-1.0)  # ignore self
    nn_sim = sim.max(dim=-1).values  # closest neighbour cosine similarity
    nn_dist = (2.0 - 2.0 * nn_sim).clamp(min=eps).sqrt()
    return -nn_dist.clamp(min=eps).log().mean()


def _encode(self, vit, images, mask=None):
    x = vit.patch_embed(images)
    # ``_pos_embed`` needs 4D when ``dynamic_img_size=True``, so we reshape to
    # 3D only for the mask substitution and back afterwards.
    is_4d = x.ndim == 4
    if mask is not None:
        if is_4d:
            B_, H_, W_, D_ = x.shape
            x = x.reshape(B_, H_ * W_, D_)
        m = mask.unsqueeze(-1)
        x = x * (1 - m) + self.mask_token.expand_as(x) * m
        if is_4d:
            x = x.reshape(B_, H_, W_, D_)
    x = vit._pos_embed(x)  # [B, 1 + N_patches, D]
    # Insert learnable register tokens between CLS and patches.
    regs = vit.register_tokens.expand(x.shape[0], -1, -1)
    x = torch.cat([x[:, :1], regs, x[:, 1:]], dim=1)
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
