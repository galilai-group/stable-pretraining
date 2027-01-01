"""MSN forward function (also used by PMSN)."""

from typing import Any

import torch
import torch.nn.functional as F

from stable_pretraining.losses.utils import sinkhorn_knopp
from stable_pretraining.methods._common import _get_views_list
from stable_pretraining.utils import all_reduce, get_world_size

__all__ = ["msn"]


def msn(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for MSN (Masked Siamese Networks) and PMSN.

    The EMA teacher sees the second view unmasked; the student sees the first
    view with a random subset of patch embeddings replaced by ``mask_token``.
    Both CLS features go through the prototype head; the loss is the
    cross-entropy between the student's softmax and the teacher's Sinkhorn-Knopp
    targets plus ``me_max_weight`` times the negative entropy of the mean student
    prediction (mean-entropy maximisation).

    When the module carries a ``_prior`` buffer (as
    :class:`~stable_pretraining.methods.PMSN` does), the loss also adds
    ``prior_weight * KL(mean student prediction || _prior)``, the prior-matching
    term of PMSN :cite:`assran2023hidden`.

    Args:
        self: Module instance (automatically bound) with required attributes:

            - backbone: TeacherStudentWrapper around a timm ViT (``patch_embed``,
              ``cls_token``, ``pos_embed``, ``pos_drop``, ``blocks``, ``norm``)
            - projector: TeacherStudentWrapper for the prototype head
            - mask_token: ``nn.Parameter`` of shape ``[1, 1, embed_dim]``
            - mask_ratio (float): Fraction of patches masked for the student
            - temperature_student (float): Student softmax temperature
            - temperature_teacher (float): Teacher Sinkhorn-Knopp temperature
            - me_max_weight (float): Weight on the mean-entropy term

            Optional (PMSN): ``_prior`` (``[n_prototypes]`` tensor summing to
            one) and ``prior_weight`` (float).
        batch: A two-view batch (``{"views": [view1, view2]}`` or a dict of two
            named views) for training, or a single-view dict with ``"image"``.
        stage: Stage name passed by :class:`~stable_pretraining.Module`, used
            as the logging prefix.

    Returns:
        Dictionary containing:

            - 'embedding': Teacher backbone CLS features (``[B, D]`` of the
              second view in training)
            - 'loss': MSN (or PMSN) loss (training only)
            - 'student_logits', 'teacher_logits': Prototype logits (training;
              teacher logits detached)
            - 'kl_loss': Detached prior-matching term (PMSN only)
            - 'label': Labels if present, matching 'embedding'

    Note:
        Introduced in the MSN paper :cite:`assran2022masked`. Requires
        :class:`~stable_pretraining.callbacks.TeacherStudentCallback` for the EMA
        teacher updates when used through :class:`~stable_pretraining.Module`.
    """
    out = {}
    has_cls = getattr(self.backbone.student, "cls_token", None) is not None

    views = _get_views_list(batch)
    if views is None:
        # Single view: teacher CLS embedding for probes.
        if "label" in batch:
            out["label"] = batch["label"]
        with torch.no_grad():
            feats = self.backbone.forward_teacher(batch["image"])
            cls = _to_cls(feats)
        out["embedding"] = cls.detach()
        return out

    if not self.training:
        if "label" in views[0]:
            out["label"] = torch.cat([view["label"] for view in views], dim=0)
        with torch.no_grad():
            feats = self.backbone.forward_teacher(
                torch.cat([view["image"] for view in views], dim=0)
            )
            cls = _to_cls(feats)
        out["embedding"] = cls.detach()
        return out

    if len(views) != 2:
        raise ValueError(f"MSN requires exactly 2 views, got {len(views)}.")
    view1, view2 = views[0]["image"], views[1]["image"]
    if "label" in views[1]:
        out["label"] = views[1]["label"]

    # Teacher: unmasked view2
    with torch.no_grad():
        t_feats = _encode(self, self.backbone.teacher, view2, None, has_cls)
        t_cls = _to_cls(t_feats)
        t_logits = self.projector.forward_teacher(t_cls)

    # Student: masked view1
    B = view1.shape[0]
    with torch.no_grad():
        n_patches = self.backbone.student.patch_embed(view1[:1]).shape[1]
    mask = _random_mask(self, B, n_patches, device=view1.device)
    s_feats = _encode(self, self.backbone.student, view1, mask, has_cls)
    s_cls = _to_cls(s_feats)
    s_logits = self.projector.forward_student(s_cls)

    # Sinkhorn-Knopp on the teacher targets to enforce a balanced
    # prototype distribution; cross-entropy student vs teacher.
    teacher_probs = sinkhorn_knopp(
        teacher_output=t_logits,
        teacher_temp=self.temperature_teacher,
        num_samples=t_logits.shape[0],
    )
    student_log_probs = F.log_softmax(s_logits / self.temperature_student, dim=-1)
    ce = -(teacher_probs * student_log_probs).sum(dim=-1).mean()

    # Mean-entropy maximisation: prevent collapse to a single prototype
    # by maximising the entropy of the student distribution averaged over all GPUs.
    mean_p = F.softmax(s_logits / self.temperature_student, dim=-1).mean(dim=0)
    mean_p = all_reduce(mean_p) / get_world_size()
    me_max = (mean_p * mean_p.clamp(min=1e-8).log()).sum()

    loss = ce + self.me_max_weight * me_max

    if getattr(self, "_prior", None) is not None:
        # PMSN: KL(p̄ ‖ π) regularisation towards the prior.
        kl = _prior_kl(self, mean_p)
        loss = loss + self.prior_weight * kl
        out["kl_loss"] = kl.detach()

    out["loss"] = loss
    out["embedding"] = t_cls.detach()
    out["student_logits"] = s_logits
    out["teacher_logits"] = t_logits.detach()
    self.log(
        f"{stage}/loss",
        out["loss"],
        on_step=True,
        on_epoch=True,
        sync_dist=True,
        prog_bar=True,
    )
    return out


def _to_cls(features: torch.Tensor) -> torch.Tensor:
    if features.ndim == 2:
        return features
    if features.ndim == 3:
        return features[:, 0]
    raise ValueError(f"Unexpected backbone output shape {tuple(features.shape)}")


def _encode(self, vit, images, mask, has_cls):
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


def _random_mask(self, B, N, device):
    n_mask = int(round(N * self.mask_ratio))
    noise = torch.rand(B, N, device=device)
    order = noise.argsort(dim=1)
    mask = torch.zeros(B, N, device=device)
    mask.scatter_(1, order[:, :n_mask], 1.0)
    return mask


def _prior_kl(self, mean_p: torch.Tensor) -> torch.Tensor:
    """Compute KL(p̄ ‖ π).

    p̄ = mean_i softmax(s_logits_i / T_student), over the batches of all GPUs
    KL(p̄ ‖ π) = Σ_k p̄_k log(p̄_k / π_k)
    """
    mean_p = mean_p.clamp(min=1e-8)
    prior = self._prior.clamp(min=1e-8)
    return (mean_p * (mean_p.log() - prior.log())).sum()
