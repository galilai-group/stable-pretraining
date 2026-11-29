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

from typing import Any, Optional, Sequence, Union

import torch
import torch.nn as nn

from stable_pretraining import Module
from stable_pretraining.backbone import from_timm
from stable_pretraining.forward import simclr
from stable_pretraining.losses import HCLLoss

# Official HCL recipe: Adam with a constant learning rate.
_OFFICIAL_OPTIM = {
    "optimizer": {"type": "Adam", "lr": 1e-3, "weight_decay": 1e-6},
    "scheduler": {"type": "ConstantLR", "factor": 1.0, "total_iters": 0},
    "interval": "epoch",
}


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

    The forward pass is :func:`stable_pretraining.forward.simclr`: two views
    in a batch produce ``{"embedding", "loss"}`` (plus ``"label"`` when present),
    a single view produces ``{"embedding"}``. The module therefore trains
    directly with :class:`~stable_pretraining.Manager` and works with the
    usual callbacks (``OnlineProbe``, ``OnlineKNN``, ...).

    :param encoder_name: timm model name (e.g. ``"resnet50"``,
        ``"vit_small_patch16_224"``) or a pre-instantiated ``nn.Module`` whose
        ``forward`` returns a ``[B, D]`` tensor.
    :param projector_dims: Hidden + output dimensions of the projector.
        ``(512, 128)`` matches the official implementation.
    :param temperature: Softmax temperature (0.5 in the paper).
    :param beta: Hardness concentration (1.0 is the official default).
    :param tau_plus: Class prior for debiasing (0.1 is the official default).
    :param low_resolution: Adapt first conv for 32x32 inputs (CIFAR-style).
    :param pretrained: Load pretrained timm weights for the encoder.
    :param optim: ``Module`` optimizer config. Defaults to the official recipe,
        Adam (lr 1e-3, weight decay 1e-6) with a constant learning rate.

    Example::

        model = HCL(encoder_name="resnet18", low_resolution=True)

        views = [{"image": torch.randn(64, 3, 32, 32)} for _ in range(2)]
        out = model({"views": views}, stage="fit")
        out["loss"].backward()

        # eval: single view, no loss
        model.eval()
        out = model({"image": torch.randn(64, 3, 32, 32)}, stage="validate")
        features = out["embedding"]  # [64, embed_dim]
    """

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "resnet50",
        projector_dims: Sequence[int] = (512, 128),
        temperature: float = 0.5,
        beta: float = 1.0,
        tau_plus: float = 0.1,
        low_resolution: bool = False,
        pretrained: bool = False,
        optim: Optional[dict] = None,
    ):
        super().__init__(optim=_OFFICIAL_OPTIM if optim is None else optim)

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

    def forward(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
        """Run :func:`stable_pretraining.forward.simclr` with the HCL loss.

        :param batch: Two-view batch (``{"views": [view1, view2]}`` or a dict of
            named views, as produced by ``MultiViewTransform``) for training, or a
            single-view batch (``{"image": ...}``) for evaluation.
        :param stage: Training stage (``"fit"``, ``"validate"``, ...).
        :return: Dict with ``"embedding"`` (``[2B, D]`` for two views), ``"loss"``
            in training, and ``"label"`` when the batch has labels.
        """
        return simclr(self, batch, stage)
