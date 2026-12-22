"""HCL: Contrastive Learning with Hard Negative Samples.

SimCLR-style contrastive learning in which the negatives of each anchor are
reweighted toward *hard* negatives (those most similar to the anchor) with a
concentration parameter ``beta``, combined with the debiasing correction
``tau_plus`` of Debiased Contrastive Learning. No labels are used: hardness is
estimated from the embedding similarities alone.

Special cases:

- ``beta=0, tau_plus=0`` recovers NT-Xent (SimCLR) exactly.
- ``beta=0, tau_plus>0`` recovers Debiased Contrastive Learning.

References:
    Robinson et al. "Contrastive Learning with Hard Negative Samples."
    ICLR 2021. https://arxiv.org/abs/2010.04592
    (official code: https://github.com/joshr17/HCL)

    Chuang et al. "Debiased Contrastive Learning." NeurIPS 2020.
    https://arxiv.org/abs/2007.00224

Example::

    import lightning as pl
    import stable_pretraining as spt

    # Trains with the official recipe (Adam, constant rate) by default.
    model = spt.HCL(encoder_name="resnet18", low_resolution=True)
    trainer = pl.Trainer(max_epochs=400)
    spt.Manager(trainer=trainer, module=model, data=data)()

The loss, :class:`~stable_pretraining.losses.HCLLoss`, is also a drop-in
replacement for ``NTXEntLoss`` in the composable ``forward.simclr`` pipeline::

    module = spt.Module(
        forward=spt.forward.simclr,
        backbone=backbone,
        projector=projector,
        simclr_loss=spt.losses.HCLLoss(temperature=0.5, beta=1.0, tau_plus=0.1),
    )
"""

import copy
from dataclasses import dataclass
from typing import Optional, Sequence, Union

import torch
import torch.nn as nn
from transformers.utils import ModelOutput

from stable_pretraining import Module
from stable_pretraining.backbone import from_timm
from stable_pretraining.forward import simclr as simclr_forward
from stable_pretraining.losses import HCLLoss

# Official HCL recipe: Adam with a constant learning rate.
_OFFICIAL_OPTIM = {
    "optimizer": {"type": "Adam", "lr": 1e-3, "weight_decay": 1e-6},
    "scheduler": {"type": "ConstantLR", "factor": 1.0, "total_iters": 0},
    "interval": "epoch",
}


@dataclass
class HCLOutput(ModelOutput):
    """Output from HCL forward pass.

    :ivar loss: HCL contrastive loss (0 in eval mode)
    :ivar embedding: Backbone features [B, D] in eval mode, [2B, D] in train mode
    :ivar projection: Projector outputs [2B, P] (None in eval mode)
    """

    loss: torch.Tensor = None
    embedding: torch.Tensor = None
    projection: Optional[torch.Tensor] = None


def _build_projector(in_dim: int, dims: Sequence[int]) -> nn.Module:
    """Projector from the official HCL code: [Linear(no bias) -> BN -> ReLU]* -> Linear.

    :param in_dim: Backbone output dimension
    :param dims: Hidden + output dimensions, e.g. ``(512, 128)`` (official)
    """
    if len(dims) < 1:
        raise ValueError(
            "projector_dims must contain at least one entry (the output dim)"
        )
    layers = []
    prev = in_dim
    for dim in dims[:-1]:
        layers += [
            nn.Linear(prev, dim, bias=False),
            nn.BatchNorm1d(dim),
            nn.ReLU(inplace=True),
        ]
        prev = dim
    layers.append(nn.Linear(prev, dims[-1], bias=True))
    return nn.Sequential(*layers)


class HCL(Module):
    """HCL: contrastive learning with hard negative sampling.

    Architecture:
        - **Backbone**: any feature extractor producing a flat [B, D] embedding
          (timm ViT/ResNet with the head removed)
        - **Projector**: MLP ``Linear -> BN -> ReLU -> Linear`` (official HCL head)
        - **Loss**: :class:`~stable_pretraining.losses.HCLLoss`

    Called on image tensors, ``forward(view1, view2)`` returns an
    :class:`HCLOutput`. Called as ``model(batch, stage="fit")`` on a batch dict
    (as :class:`~stable_pretraining.Module` training and validation steps do),
    it runs :func:`stable_pretraining.forward.simclr` with the HCL loss and
    returns its output dict, so the class trains directly with
    :class:`~stable_pretraining.Manager` and works with the usual callbacks.

    :param encoder_name: timm model name (e.g. ``"vit_small_patch16_224"``,
        ``"resnet50"``; the paper uses a ResNet-50) or a pre-instantiated
        ``nn.Module`` whose ``forward`` returns a ``[B, D]`` tensor.
    :param projector_dims: Hidden + output dimensions of the projector.
        ``(512, 128)`` matches the official implementation.
    :param temperature: Softmax temperature (0.5 in the paper).
    :param beta: Hardness concentration (1.0 is the official default).
    :param tau_plus: Class prior for debiasing (0.1 is the official default).
    :param low_resolution: Adapt first conv for 32x32 inputs (CIFAR-style).
    :param pretrained: Load pretrained timm weights for the encoder.

    The default ``model.optim`` is the official recipe: Adam (lr 1e-3, weight
    decay 1e-6) at a constant learning rate. Override it by assigning
    ``model.optim = {...}``.

    Example::

        model = HCL(encoder_name="resnet18", low_resolution=True)

        v1 = torch.randn(64, 3, 32, 32)
        v2 = torch.randn(64, 3, 32, 32)
        out = model(v1, v2)
        out.loss.backward()

        # eval: single view, no loss
        model.eval()
        out = model(v1)
        features = out.embedding  # [64, embed_dim]
    """

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_dims: Sequence[int] = (512, 128),
        temperature: float = 0.5,
        beta: float = 1.0,
        tau_plus: float = 0.1,
        low_resolution: bool = False,
        pretrained: bool = False,
    ):
        super().__init__()
        self.optim = copy.deepcopy(_OFFICIAL_OPTIM)

        if isinstance(encoder_name, str):
            self.backbone = from_timm(
                encoder_name,
                num_classes=0,
                low_resolution=low_resolution,
                pretrained=pretrained,
            )
        else:
            self.backbone = encoder_name

        with torch.no_grad():
            dummy = torch.zeros(1, 3, 224, 224)
            embed_dim = self.backbone(dummy).shape[-1]
        self.embed_dim = embed_dim

        self.projector = _build_projector(embed_dim, list(projector_dims))
        self.hcl_loss = HCLLoss(temperature=temperature, beta=beta, tau_plus=tau_plus)

    @property
    def simclr_loss(self) -> HCLLoss:
        """The contrastive loss, under the name ``forward.simclr`` looks it up by."""
        return self.hcl_loss

    def forward(
        self,
        view1: Union[torch.Tensor, dict],
        view2: Optional[Union[torch.Tensor, str]] = None,
        stage: Optional[str] = None,
    ) -> Union[HCLOutput, dict]:
        """Run HCL on two views, or on a batch dict with a stage.

        :param view1: First augmented view [B, C, H, W] (or single view at
            eval), or a batch dict (``{"views": [...]}`` for training,
            ``{"image": ...}`` for evaluation).
        :param view2: Second augmented view [B, C, H, W]. If ``None``, returns
            only the backbone embedding (eval mode). With a batch dict, the
            stage may be passed here positionally (``model(batch, "fit")``).
        :param stage: Training stage; required with a batch dict.
        :return: :class:`HCLOutput` for tensors; for a batch dict, the output
            dict of :func:`stable_pretraining.forward.simclr` (``"embedding"``,
            ``"loss"`` in training, ``"label"`` when present).
        """
        if isinstance(view1, dict):
            # OnlineProbe calls ``fn(batch, stage)`` positionally.
            if stage is None and isinstance(view2, str):
                stage = view2
            if stage is None:
                raise ValueError(
                    "A batch dict needs a stage, e.g. model(batch, stage='fit')."
                )
            return simclr_forward(self, view1, stage)

        if view2 is None:
            embedding = self.backbone(view1)
            return HCLOutput(
                loss=torch.zeros((), device=embedding.device, dtype=embedding.dtype),
                embedding=embedding,
                projection=None,
            )

        h1 = self.backbone(view1)
        h2 = self.backbone(view2)
        z1 = self.projector(h1)
        z2 = self.projector(h2)
        loss = self.hcl_loss(z1, z2)
        return HCLOutput(
            loss=loss,
            embedding=torch.cat([h1, h2], dim=0),
            projection=torch.cat([z1, z2], dim=0),
        )
