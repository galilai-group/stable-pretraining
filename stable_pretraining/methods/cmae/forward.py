"""CMAE forward function."""

from typing import Any

import torch
import torch.nn.functional as F

from stable_pretraining.backbone import patchify
from stable_pretraining.methods._common import _get_views_list

__all__ = ["cmae"]


def _encode(self, vit, images, mask=None):
    x = vit.patch_embed(images)
    if mask is not None:
        m = mask.unsqueeze(-1)
        x = x * (1 - m) + self.mask_token.expand_as(x) * m
    if self.has_cls:
        cls = vit.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)
    x = x + vit.pos_embed
    x = vit.pos_drop(x)
    x = vit.blocks(x)
    return vit.norm(x)


def _split(self, features):
    if features.ndim == 2:
        return features, None
    if self.has_cls:
        return features[:, 0], features[:, 1:]
    return features.mean(dim=1), features


def _random_mask(self, B, N, device):
    n_mask = int(round(N * self.mask_ratio))
    noise = torch.rand(B, N, device=device)
    order = noise.argsort(dim=1)
    mask = torch.zeros(B, N, device=device)
    mask.scatter_(1, order[:, :n_mask], 1.0)
    return mask


def cmae(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for CMAE (Contrastive Masked Autoencoders) :cite:`huang2023contrastive`.

    The student encodes a masked first view and reconstructs its normalised
    pixels at masked positions; its projected and predicted CLS token is pulled
    (negative cosine similarity) towards the EMA teacher's projected CLS token of
    the unmasked second view. The loss is ``recon + contrast_weight * contrast``.

    Args:
        self: Module instance (automatically bound) with required attributes:

            - backbone: :class:`~stable_pretraining.backbone.TeacherStudentWrapper`
              around a timm-style ViT (``patch_embed``, optional ``cls_token``,
              ``pos_embed``, ``pos_drop``, ``blocks``, ``norm``)
            - projector: ``TeacherStudentWrapper`` around the projection MLP
            - predictor: Student-only prediction MLP
            - mask_token: Learnable ``[1, 1, D]`` token for masked patches
            - recon_head: Linear head mapping ``D`` to ``in_channels * patch_size**2``
            - has_cls: Whether the encoder prepends a CLS token
            - patch_size, mask_ratio, contrast_weight, in_channels: Hyperparameters
        batch: Either ``{"views": [view1, view2]}`` (training: two view dicts with
            ``"image"``) or ``{"image": ...}`` (single view), with optional ``"label"``
        stage: Training stage (``"fit"``, ``"validate"``, ...)

    Returns:
        Dictionary containing:

            - 'embedding': Teacher CLS token (of the second view in training;
              of every view, concatenated, otherwise)
            - 'loss', 'loss_recon', 'loss_contrast': Total loss and its two
              (detached) terms (training with two views only)
            - 'label': Labels if present (for probes/callbacks)

    Note:
        The teacher is updated by
        :class:`~stable_pretraining.callbacks.TeacherStudentCallback`
        (added automatically by :class:`~stable_pretraining.Manager` when the
        module holds a ``TeacherStudentWrapper``).
    """
    out = {}
    views = _get_views_list(batch)
    if views is None or not self.training:
        # Teacher embedding of every view (evaluation, or a single view).
        views = [batch] if views is None else views
        embeddings = []
        for view in views:
            with torch.no_grad():
                feats = self.backbone.forward_teacher(view["image"])
                cls, _ = _split(self, feats)
            embeddings.append(cls.detach())
        out["embedding"] = torch.cat(embeddings, dim=0)
        if "label" in views[0]:
            out["label"] = torch.cat([view["label"] for view in views], dim=0)
        return out

    if len(views) != 2:
        raise ValueError(
            f"CMAE requires exactly 2 views, got {len(views)}. "
            "For other configurations, please implement a custom forward function."
        )
    view1, view2 = views[0]["image"], views[1]["image"]

    # Student: masked view1 → reconstruct + contrast.
    B = view1.shape[0]
    with torch.no_grad():
        n_patches = self.backbone.student.patch_embed(view1[:1]).shape[1]
    mask = _random_mask(self, B, n_patches, device=view1.device)

    s_feats = _encode(self, self.backbone.student, view1, mask=mask)
    s_cls, s_patches = _split(self, s_feats)
    zs = self.projector.forward_student(s_cls)
    ps = self.predictor(zs)

    # Reconstruction (only on masked positions, using normalised pixel target)
    target = patchify(view1, (self.in_channels, self.patch_size, self.patch_size))
    m = target.mean(dim=-1, keepdim=True)
    v = target.var(dim=-1, keepdim=True)
    target = (target - m) / (v + 1e-6).sqrt()
    recon = self.recon_head(s_patches)
    loss_per = F.mse_loss(recon, target, reduction="none").mean(dim=-1)
    loss_recon = (loss_per * mask).sum() / mask.sum().clamp(min=1.0)

    # Teacher: unmasked view2 → contrastive target.
    with torch.no_grad():
        t_feats = _encode(self, self.backbone.teacher, view2, mask=None)
        t_cls, _ = _split(self, t_feats)
        zt = self.projector.forward_teacher(t_cls)

    # Negative cosine similarity (BYOL-style)
    ps_n = F.normalize(ps, dim=-1)
    zt_n = F.normalize(zt, dim=-1)
    loss_contrast = -(ps_n * zt_n).sum(dim=-1).mean()

    loss = loss_recon + self.contrast_weight * loss_contrast

    out["loss"] = loss
    out["loss_recon"] = loss_recon.detach()
    out["loss_contrast"] = loss_contrast.detach()
    out["embedding"] = t_cls.detach()
    if "label" in views[0]:
        out["label"] = views[0]["label"]
    self.log(
        f"{stage}/loss",
        out["loss"],
        on_step=True,
        on_epoch=True,
        sync_dist=True,
    )
    return out
