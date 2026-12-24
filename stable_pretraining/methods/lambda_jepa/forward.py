"""λ-JEPA forward function."""

from typing import Any, Optional

import torch

from stable_pretraining.methods._common import _get_views_list

__all__ = ["lambda_jepa"]


def _lambda_jepa_invariance(
    z: torch.Tensor, target: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Mean squared distance between all pairs of view projections.

    The mean over view pairs equals ``2V / (V - 1)`` times the mean squared
    distance to the view center; with ``target`` the center is replaced by it.

    Args:
        z: View projections of shape ``[V, N, K]``.
        target: Optional per-image target of shape ``[N, K]``.

    Returns:
        Scalar invariance loss.
    """
    n_views = z.size(0)
    center = z.mean(0, keepdim=True) if target is None else target.unsqueeze(0)
    return (z - center).square().mean() * (2 * n_views / (n_views - 1))


def _generator_device(device: torch.device) -> torch.device:
    """Return the device to create a seeded generator on for tensors on ``device``.

    Neuron rejects explicit device generators, so its generators live on CPU and
    the draws are moved to the device afterwards.
    """
    device = torch.device(device)
    return torch.device("cpu") if device.type == "neuron" else device


def _sacreg_generator(self, device: torch.device) -> torch.Generator:
    """Return a generator seeded with the training step for the SACReg bases.

    Args:
        self: Module with a ``slice_step`` long buffer, advanced by one per call.
        device: Device of the embeddings.

    Returns:
        Generator seeded with rank 0's step, so that all ranks draw the same bases.
    """
    with torch.no_grad():
        step = self.slice_step.clone()
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.broadcast(step, src=0)
        self.slice_step.add_(1)
    return torch.Generator(device=_generator_device(device)).manual_seed(step.item())


def lambda_jepa(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for λ-JEPA (multi-view invariance with SACReg).

    λ-JEPA makes the projections of several augmented views of an image agree,
    while SACReg pushes the view centers of the projections and of the backbone
    representations toward an isotropic Gaussian::

        loss = w_inv * invariance + beta_z * SACReg(z̄) + beta_h * SACReg(h̄)

    The invariance term is the mean squared distance between all pairs of
    projected views, or, when ``backbone`` and ``projector`` are
    :class:`~stable_pretraining.TeacherStudentWrapper`, the squared distance of
    each view to the mean projection of the views under the EMA teacher.

    Args:
        self: Module instance with required attributes:

            - backbone: Feature extraction network, or a TeacherStudentWrapper
              for the EMA target
            - projector: Projection head, wrapped like ``backbone``
            - sacreg_z: SACRegLoss on the view centers of the projections
            - sacreg_h: SACRegLoss on the view centers of the backbone features
            - slice_step: Long buffer counting the steps (seeds the SACReg bases)
            - w_inv, beta_z, beta_h: Weights of the three loss terms

        batch: Either ``{"views": [view dicts]}`` (from MultiViewTransform with
            a list of transforms, at least two views of the same size) or a
            single dict with ``"image"`` (for validation/single-view)
        stage: Training stage ('train', 'val', or 'test')

    Returns:
        Dictionary containing:
            - 'embedding': Backbone features (of the student when using an EMA target)
            - 'loss': Combined loss (during training only)
            - 'inv_loss', 'sacreg_z_loss', 'sacreg_h_loss': Loss terms (during training only)
            - 'label': Labels if present (for probes/callbacks)

    Note:
        Introduced in the λ-JEPA paper :cite:`demirel2026lambda`.

    Example:
        ::

            import torch
            import stable_pretraining as spt
            from stable_pretraining.forward import lambda_jepa

            backbone = spt.backbone.from_torchvision("resnet50")
            module = spt.Module(
                forward=lambda_jepa,
                backbone=backbone,
                projector=torch.nn.Linear(2048, 256),
                sacreg_z=spt.losses.SACRegLoss(slice_dim=128),
                sacreg_h=spt.losses.SACRegLoss(slice_dim=256),
                w_inv=22.81,
                beta_z=222.26,
                beta_h=4.054,
                optim={"optimizer": {"type": "AdamW", "lr": 1e-3}},
            )
            module.register_buffer("slice_step", torch.zeros((), dtype=torch.long))
    """
    out = {}
    ema_target = hasattr(self.backbone, "forward_teacher")
    student = self.backbone.forward_student if ema_target else self.backbone

    views = _get_views_list(batch)
    if views is None:
        # Single-view validation
        out["embedding"] = student(batch["image"])
        if "label" in batch:
            out["label"] = batch["label"]
        return out

    if len(views) < 2:
        raise ValueError(f"λ-JEPA requires at least 2 views, got {len(views)}.")
    n_views, batch_size = len(views), views[0]["image"].shape[0]
    images = torch.cat([view["image"] for view in views], dim=0)
    if "label" in views[0]:
        out["label"] = torch.cat([view["label"] for view in views], dim=0)

    features = student(images)
    out["embedding"] = features.detach()
    if not self.training:
        return out

    if ema_target:
        projected = self.projector.forward_student(features)
        with torch.no_grad():
            target = self.projector.forward_teacher(
                self.backbone.forward_teacher(images)
            )
        target = target.view(n_views, batch_size, -1).mean(0)
    else:
        projected = self.projector(features)
        target = None

    h = features.view(n_views, batch_size, -1)
    z = projected.view(n_views, batch_size, -1)
    generator = _sacreg_generator(self, z.device)
    out["inv_loss"] = _lambda_jepa_invariance(z, target)
    out["sacreg_z_loss"] = self.sacreg_z(z.mean(0), generator)
    out["sacreg_h_loss"] = self.sacreg_h(h.mean(0), generator)
    out["loss"] = (
        self.w_inv * out["inv_loss"]
        + self.beta_z * out["sacreg_z_loss"]
        + self.beta_h * out["sacreg_h_loss"]
    )
    for name in ("inv_loss", "sacreg_z_loss", "sacreg_h_loss", "loss"):
        self.log(
            f"{stage}/{name}",
            out[name],
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            prog_bar=name == "loss",
        )
    return out
