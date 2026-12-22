"""λ-JEPA: Spectral Anti-Collapse Regularization for Self-Supervised Learning.

Self-supervised learning via multi-view invariance combined with SACReg, a
sliced Gaussian moment regularizer that pushes the per-image view centers of
both the projected embeddings and the backbone representations toward an
isotropic Gaussian.

References:
    Demirel et al. "λ-JEPA: Spectral Anti-Collapse Regularization for
    Self-Supervised Learning." 2026.
    https://arxiv.org/abs/2609.35288

Example::

    from stable_pretraining.methods import LambdaJEPA

    model = LambdaJEPA("vit_small_patch16_224")

    views = [torch.randn(4, 3, 224, 224) for _ in range(4)]
    model.train()
    output = model(views)
    output.loss.backward()

    model.eval()
    output = model(torch.randn(4, 3, 224, 224))
    features = output.embedding  # [N, D]
"""

from dataclasses import dataclass
from typing import Optional, Sequence, Union

import torch
import torch.nn as nn
from transformers.utils import ModelOutput

from stable_pretraining import Module
from stable_pretraining.backbone import MLP, TeacherStudentWrapper, from_timm
from stable_pretraining.forward import (
    _generator_device,
    _lambda_jepa_invariance,
    _sacreg_generator,
)
from stable_pretraining.forward import lambda_jepa as lambda_jepa_forward
from stable_pretraining.losses import SACRegLoss


@dataclass
class LambdaJEPAOutput(ModelOutput):
    """Output from LambdaJEPA forward pass.

    :ivar loss: ``w_inv * inv_loss + beta_z * sacreg_z_loss + beta_h *
        sacreg_h_loss`` (0 for a single view)
    :ivar embedding: Student backbone features [V*N, D] (detached) for several
        views, [N, D] for a single view
    :ivar projection: Student projector outputs [V*N, K] (None for a single view)
    :ivar inv_loss: Invariance term
    :ivar sacreg_z_loss: SACReg term on the view centers of the projections
    :ivar sacreg_h_loss: SACReg term on the view centers of the backbone features
    """

    loss: torch.Tensor = None
    embedding: torch.Tensor = None
    projection: Optional[torch.Tensor] = None
    inv_loss: Optional[torch.Tensor] = None
    sacreg_z_loss: Optional[torch.Tensor] = None
    sacreg_h_loss: Optional[torch.Tensor] = None


class LambdaJEPA(Module):
    """λ-JEPA: multi-view invariance + SACReg on the projector and backbone.

    Architecture:
        - **Backbone**: timm model (CLS-pooled for ViTs, ``num_classes=0``)
        - **Projector**: BN+ReLU MLP (``embed_dim → 2048 → 2048 → 256``)
        - **Loss**: ``w_inv * invariance + β_z * SACReg(z̄) + β_h * SACReg(h̄)``

    The invariance term penalizes the MSE between each view's projection and
    the per-image center of an EMA copy of the backbone and projector
    (``ema_target=True``), or between all pairs of view projections
    (``ema_target=False``). The SACReg terms are applied to the per-image
    centers ``z̄`` and ``h̄`` of the projections and of the backbone
    embeddings.

    :param encoder_name: timm model name (e.g., ``"vit_small_patch16_224"``) or
        a pre-instantiated ``nn.Module`` returning ``[B, D]`` features.
    :param projector_dims: Hidden + output dimensions of the BN+ReLU MLP
        projector (default ``(2048, 2048, 256)``, as in the paper).
    :param w_inv: Weight on the invariance term (default: 31.07)
    :param beta_z: Weight on the projector SACReg term (default: 225.50)
    :param beta_h: Weight on the backbone SACReg term (default: 1.671)
    :param z_slice_dim: Slice width of the projector SACReg term (default: 128)
    :param h_slice_dim: Slice width of the backbone SACReg term (default: 128)
    :param eps: Covariance ridge of the SACReg terms (default: 1e-4)
    :param z_queue_length: Queue length of the projector SACReg term
        (default: 384, i.e. 3 steps of batch 128)
    :param h_queue_length: Queue length of the backbone SACReg term
        (default: 384, i.e. 3 steps of batch 128)
    :param ema_target: Use the EMA-target invariance instead of the pairwise
        one (default: True)
    :param ema_decay_start: Initial EMA decay when ``ema_target`` (default: 0.996)
    :param ema_decay_end: Final EMA decay when ``ema_target`` (default: 1.0)
    :param drop_path_rate: Stochastic depth rate of a timm backbone built from
        ``encoder_name`` (default: 0.1)
    :param low_resolution: Adapt first conv for low-res input.
    :param pretrained: Load pretrained timm weights.

    Note:
        - The defaults are the paper's ImageNet-1k ViT-S/16 setting (6 views,
          batch 128). For ViT-B/16 the paper uses ``w_inv=22.81``,
          ``beta_z=222.26``, ``beta_h=4.054``, ``h_slice_dim=256`` and
          ``h_queue_length=896``; on ImageNet-100 (ViT-S/16, 4 views) it uses
          the pairwise invariance (``ema_target=False``) with ``w_inv=32.8``,
          ``beta_z=157.8`` and ``beta_h=1.894``.
        - Called with a batch dict and a stage (as
          :class:`~stable_pretraining.Module` does), the forward pass is
          :func:`stable_pretraining.forward.lambda_jepa`. With
          ``ema_target``, :class:`~stable_pretraining.Manager` adds
          :class:`~stable_pretraining.callbacks.TeacherStudentCallback` to
          drive the teacher EMA updates.

    Example::

        model = LambdaJEPA("vit_small_patch16_224")
        images = torch.randn(4, 3, 224, 224)

        model.train()
        output = model([images] * 6)  # or model(view1, view2)
        output.loss.backward()

        model.eval()
        features = model(images).embedding  # [4, 384]

    Example with :class:`~stable_pretraining.Manager`::

        model = LambdaJEPA("vit_small_patch16_224")
        model.optim = {"optimizer": {"type": "AdamW", "lr": 1e-3, "weight_decay": 0.05}}
        spt.Manager(trainer=trainer, module=model, data=data)()
    """

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_dims: Sequence[int] = (2048, 2048, 256),
        w_inv: float = 31.07,
        beta_z: float = 225.50,
        beta_h: float = 1.671,
        z_slice_dim: int = 128,
        h_slice_dim: int = 128,
        eps: float = 1e-4,
        z_queue_length: int = 384,
        h_queue_length: int = 384,
        ema_target: bool = True,
        ema_decay_start: float = 0.996,
        ema_decay_end: float = 1.0,
        drop_path_rate: float = 0.1,
        low_resolution: bool = False,
        pretrained: bool = False,
    ):
        super().__init__()

        if isinstance(encoder_name, str):
            backbone = from_timm(
                encoder_name,
                num_classes=0,
                low_resolution=low_resolution,
                pretrained=pretrained,
                drop_path_rate=drop_path_rate,
                **({"dynamic_img_size": True} if "vit" in encoder_name else {}),
            )
        else:
            backbone = encoder_name

        # Detect embedding dimension by running a tiny dummy input
        with torch.no_grad():
            embed_dim = backbone(torch.zeros(1, 3, 224, 224)).shape[-1]
        self.embed_dim = embed_dim

        if len(projector_dims) < 1:
            raise ValueError("projector_dims must contain at least the output dim")
        projector = MLP(
            in_channels=embed_dim,
            hidden_channels=list(projector_dims),
            norm_layer="batch_norm",
            activation_layer=nn.ReLU,
            inplace=True,
            dropout=0.0,
        )

        if ema_target:
            backbone = TeacherStudentWrapper(
                backbone,
                warm_init=True,
                base_ema_coefficient=ema_decay_start,
                final_ema_coefficient=ema_decay_end,
            )
            projector = TeacherStudentWrapper(
                projector,
                warm_init=True,
                base_ema_coefficient=ema_decay_start,
                final_ema_coefficient=ema_decay_end,
            )
        self.backbone = backbone
        self.projector = projector
        self.ema_target = ema_target

        self.sacreg_z = SACRegLoss(
            slice_dim=z_slice_dim, eps=eps, queue_length=z_queue_length
        )
        self.sacreg_h = SACRegLoss(
            slice_dim=h_slice_dim, eps=eps, queue_length=h_queue_length
        )
        self.register_buffer("slice_step", torch.zeros((), dtype=torch.long))
        self.w_inv = w_inv
        self.beta_z = beta_z
        self.beta_h = beta_h

    def forward(
        self,
        view1: Union[torch.Tensor, Sequence[torch.Tensor], dict],
        view2: Optional[Union[torch.Tensor, str]] = None,
        stage: Optional[str] = None,
    ) -> Union[LambdaJEPAOutput, dict]:
        """Forward pass.

        Called as ``model(batch, stage="fit")`` or ``model(batch, "fit")``
        (the way :class:`~stable_pretraining.Module` steps and
        :class:`~stable_pretraining.callbacks.OnlineProbe` call it), it runs
        :func:`~stable_pretraining.forward.lambda_jepa` on the batch dict and
        returns its output dict, so the class trains with
        :class:`~stable_pretraining.Manager`.

        :param view1: First augmented view [B, C, H, W] (or the single view to
            embed), a list of two or more views, or a batch dict.
        :param view2: Second augmented view [B, C, H, W], or the stage name
            when ``view1`` is a batch dict. If ``None`` and
            ``view1`` is a single tensor, only the student backbone embedding
            is returned (eval).
        :param stage: Stage name, required with a batch dict.
        :return: :class:`LambdaJEPAOutput` for tensors, the forward dict for a
            batch.
        """
        if isinstance(view1, dict):
            if stage is None and isinstance(view2, str):
                stage = view2
            if stage is None:
                raise ValueError(
                    "A batch dict needs a stage, e.g. model(batch, stage='fit')."
                )
            return lambda_jepa_forward(self, view1, stage)

        views = list(view1) if isinstance(view1, (list, tuple)) else [view1]
        if view2 is not None:
            if len(views) != 1:
                raise ValueError("Pass either a list of views or view1 and view2.")
            views.append(view2)
        student = self.backbone.forward_student if self.ema_target else self.backbone

        if len(views) == 1:
            embedding = student(views[0])
            return LambdaJEPAOutput(
                loss=torch.zeros((), device=embedding.device, dtype=embedding.dtype),
                embedding=embedding,
            )

        n_views, batch_size = len(views), views[0].shape[0]
        images = torch.cat(views, dim=0)
        features = student(images)
        if self.ema_target:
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
        if self.training:
            generator = _sacreg_generator(self, z.device)
        else:
            # Evaluation draws this step's slices without advancing the counter.
            generator = torch.Generator(device=_generator_device(z.device)).manual_seed(
                int(self.slice_step)
            )
        inv_loss = _lambda_jepa_invariance(z, target)
        sacreg_z_loss = self.sacreg_z(z.mean(0), generator)
        sacreg_h_loss = self.sacreg_h(h.mean(0), generator)
        loss = (
            self.w_inv * inv_loss
            + self.beta_z * sacreg_z_loss
            + self.beta_h * sacreg_h_loss
        )
        return LambdaJEPAOutput(
            loss=loss,
            embedding=features.detach(),
            projection=projected,
            inv_loss=inv_loss,
            sacreg_z_loss=sacreg_z_loss,
            sacreg_h_loss=sacreg_h_loss,
        )
