"""λ-JEPA: Spectral Anti-Collapse Regularization for Self-Supervised Learning.

Self-supervised learning via multi-view invariance combined with SACReg, a
sliced Gaussian moment regularizer that pushes both the projected embeddings
and the backbone representations toward an isotropic Gaussian.

References:
    Demirel et al. "λ-JEPA: Spectral Anti-Collapse Regularization for
    Self-Supervised Learning." 2026.
    https://arxiv.org/abs/2609.35288

Example::

    import stable_pretraining as spt

    model = spt.LambdaJEPA("vit_small_patch16_224")

    views = [{"image": torch.randn(4, 3, 224, 224)} for _ in range(4)]
    model.train()
    outputs = model({"views": views}, stage="fit")
    outputs["loss"].backward()

    model.eval()
    outputs = model({"image": torch.randn(4, 3, 224, 224)}, stage="validate")
    features = outputs["embedding"]  # [N, D]
"""

from typing import Any, Optional

import timm
import torch
import torch.nn as nn

from stable_pretraining import Module
from stable_pretraining.backbone import MLP, TeacherStudentWrapper
from stable_pretraining.forward import lambda_jepa
from stable_pretraining.losses import SACRegLoss


class LambdaJEPA(Module):
    """λ-JEPA: multi-view invariance + SACReg on the projector and backbone.

    Architecture:
        - **Backbone**: timm ViT (CLS-pooled, ``num_classes=0``)
        - **Projector**: MLP projection head
        - **Loss**: ``w_inv * invariance + β_z * SACReg(z̄) + β_h * SACReg(h̄)``

    The invariance term penalizes the MSE between each view's projection and
    the per-image center of an EMA copy of the backbone and projector
    (``ema_target=True``), or between all pairs of view projections
    (``ema_target=False``). The SACReg terms are applied to the per-image
    centers ``z̄`` and ``h̄`` of the projections and of the backbone
    embeddings.

    :param encoder_name: timm model name (e.g., ``"vit_base_patch16_224"``)
    :param projector: Optional projection head. When ``None``, a 3-layer
        BN+ReLU MLP (``embed_dim → 2048 → 2048 → 256``) is created.
    :param w_inv: Weight on the invariance term (default: 22.81)
    :param beta_z: Weight on the projector SACReg term (default: 222.26)
    :param beta_h: Weight on the backbone SACReg term (default: 4.054)
    :param z_slice_dim: Slice width of the projector SACReg term (default: 128)
    :param h_slice_dim: Slice width of the backbone SACReg term (default: 256)
    :param eps: Covariance ridge of the SACReg terms (default: 1e-4)
    :param z_queue_length: Queue length of the projector SACReg term
        (default: 384, i.e. 3 steps of batch 128)
    :param h_queue_length: Queue length of the backbone SACReg term
        (default: 896, i.e. 7 steps of batch 128)
    :param ema_target: Use the EMA-target invariance instead of the pairwise
        one (default: True)
    :param ema_decay_start: Initial EMA decay when ``ema_target`` (default: 0.996)
    :param ema_decay_end: Final EMA decay when ``ema_target`` (default: 1.0)
    :param pretrained: Load pretrained timm weights
    :param drop_path_rate: Stochastic depth rate for the backbone (default: 0.1)
    :param kwargs: Passed to :class:`~stable_pretraining.Module`, including
        ``optim`` and ``hparams``.

    Note:
        - The defaults are the paper's ImageNet-1k ViT-B/16 setting (6 global
          views, batch 128). For ViT-S/16 the paper uses ``w_inv=31.07``,
          ``beta_z=225.50``, ``beta_h=1.671``, ``h_slice_dim=128`` and
          ``h_queue_length=384``; on ImageNet-100 it uses the pairwise
          invariance (``ema_target=False``).
        - The forward pass is :func:`stable_pretraining.forward.lambda_jepa`.
          With ``ema_target``, :class:`~stable_pretraining.Manager` adds
          :class:`~stable_pretraining.callbacks.TeacherStudentCallback` to
          drive the teacher EMA updates.

    Example::

        model = LambdaJEPA("vit_base_patch16_224")
        images = torch.randn(4, 3, 224, 224)

        model.train()
        outputs = model({"views": [{"image": images}] * 4}, stage="fit")
        outputs["loss"].backward()

        model.eval()
        outputs = model({"image": images}, stage="validate")
        features = outputs["embedding"]  # [4, 768]

    Example with :class:`~stable_pretraining.Manager`::

        model = LambdaJEPA(
            "vit_base_patch16_224",
            optim={"optimizer": {"type": "AdamW", "lr": 1e-3, "weight_decay": 0.05}},
        )
        spt.Manager(trainer=trainer, module=model, data=data)()
    """

    def __init__(
        self,
        encoder_name: str = "vit_base_patch16_224",
        projector: Optional[nn.Module] = None,
        w_inv: float = 22.81,
        beta_z: float = 222.26,
        beta_h: float = 4.054,
        z_slice_dim: int = 128,
        h_slice_dim: int = 256,
        eps: float = 1e-4,
        z_queue_length: int = 384,
        h_queue_length: int = 896,
        ema_target: bool = True,
        ema_decay_start: float = 0.996,
        ema_decay_end: float = 1.0,
        pretrained: bool = False,
        drop_path_rate: float = 0.1,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)

        self.backbone = timm.create_model(
            encoder_name,
            pretrained=pretrained,
            num_classes=0,
            **({"dynamic_img_size": True} if "vit" in encoder_name else {}),
            drop_path_rate=drop_path_rate,
        )

        embed_dim = self.backbone.embed_dim

        if projector is None:
            projector = MLP(
                in_channels=embed_dim,
                hidden_channels=[2048, 2048, 256],
                norm_layer="batch_norm",
                activation_layer=nn.ReLU,
                inplace=True,
                dropout=0.0,
            )

        self.projector = projector
        if ema_target:
            self.backbone = TeacherStudentWrapper(
                self.backbone,
                warm_init=True,
                base_ema_coefficient=ema_decay_start,
                final_ema_coefficient=ema_decay_end,
            )
            self.projector = TeacherStudentWrapper(
                self.projector,
                warm_init=True,
                base_ema_coefficient=ema_decay_start,
                final_ema_coefficient=ema_decay_end,
            )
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
        self.embed_dim = embed_dim

    def forward(
        self, batch: dict[str, Any], stage: str = "fit"
    ) -> dict[str, torch.Tensor]:
        """Run :func:`stable_pretraining.forward.lambda_jepa` on a batch.

        Args:
            batch: ``{"views": [view dicts]}`` in training, or a dict with
                ``"image"`` for single-view evaluation.
            stage: Training stage ('fit', 'validate', 'test' or 'predict').

        Returns:
            Dictionary with ``"embedding"``, ``"label"`` when present and, in
            training, ``"loss"`` and its terms.
        """
        return lambda_jepa(self, batch, stage)
