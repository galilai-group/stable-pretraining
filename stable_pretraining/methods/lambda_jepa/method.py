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

from typing import Sequence, Union

import torch
import torch.nn as nn

from stable_pretraining.backbone import MLP, TeacherStudentWrapper, from_timm
from stable_pretraining.methods._base import Method, MethodOutput
from stable_pretraining.methods._common import _two_views_or_list

from .forward import lambda_jepa
from .loss import SACRegLoss
from .meta import META

__all__ = ["LambdaJEPA", "LambdaJEPAOutput"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
LambdaJEPAOutput = MethodOutput


class LambdaJEPA(Method):
    """λ-JEPA: multi-view invariance + SACReg on the projector and backbone :cite:`demirel2026lambda`.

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

    forward_fn = lambda_jepa
    meta = META
    inputs = _two_views_or_list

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
