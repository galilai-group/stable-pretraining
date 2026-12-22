"""ADNCE: Adjusted InfoNCE.

Contrastive learning in which each negative comparison is reweighted by a
detached Gaussian function of its cosine similarity (mean one per anchor).

References:
    Wu et al. "Understanding Contrastive Learning via Distributionally Robust
    Optimization." NeurIPS 2023. https://arxiv.org/abs/2310.11048

Example::

    from stable_pretraining.methods import ADNCE

    model = ADNCE(encoder_name="resnet50", low_resolution=True)
"""

from dataclasses import dataclass
from typing import Optional, Sequence, Union

import torch
import torch.nn as nn
from transformers.utils import ModelOutput

from stable_pretraining import Module
from stable_pretraining.backbone import from_timm
from stable_pretraining.forward import adnce as adnce_forward
from stable_pretraining.losses import ADNCELoss


@dataclass
class ADNCEOutput(ModelOutput):
    """Output from ADNCE forward pass.

    :ivar loss: ADNCE contrastive loss (0 in eval mode)
    :ivar embedding: Backbone features [B, D] in eval mode, [2B, D] in train mode
    :ivar projection: Projector outputs [2B, P] (None in eval mode)
    """

    loss: torch.Tensor = None
    embedding: torch.Tensor = None
    projection: Optional[torch.Tensor] = None


def _build_projector(in_dim: int, dims: Sequence[int]) -> nn.Module:
    """Authors' projector: [Linear(no bias) -> BN -> ReLU]* -> Linear.

    :param in_dim: Backbone output dimension
    :param dims: Hidden + output dimensions, e.g. ``(512, 128)``
    """
    if len(dims) < 1:
        raise ValueError("projector_dims must contain at least the output dim")
    layers = []
    prev = in_dim
    for dim in dims[:-1]:
        layers += [nn.Linear(prev, dim, bias=False), nn.BatchNorm1d(dim), nn.ReLU()]
        prev = dim
    layers.append(nn.Linear(prev, dims[-1]))
    return nn.Sequential(*layers)


class ADNCE(Module):
    """ADNCE: SimCLR-style contrastive learning with Gaussian-reweighted negatives.

    Architecture:
        - **Backbone**: any feature extractor producing a flat [B, D] embedding
        - **Projector**: ``Linear(no bias) -> BN -> ReLU -> Linear`` (authors' head)
        - **Loss**: :class:`~stable_pretraining.losses.ADNCELoss`

    :param encoder_name: timm model name (e.g. ``"resnet50"``) or a
        pre-instantiated ``nn.Module`` whose ``forward`` returns ``[B, D]``.
    :param projector_dims: Hidden + output dimensions of the projector.
        ``(512, 128)`` matches the authors' image implementation.
    :param temperature: Contrastive temperature (authors' CIFAR-10: 0.4).
    :param mu: Center of the Gaussian on negative cosine similarity (0.7).
    :param sigma: Width of the Gaussian (0.5).
    :param low_resolution: Adapt first conv for 32x32 inputs (CIFAR-style).
    :param pretrained: Load pretrained timm weights for the encoder.

    The default optimizer is constant-LR Adam (``lr=1e-3``), as in the
    authors' code; set ``model.optim`` to override it.

    Example::

        model = ADNCE("resnet18", low_resolution=True)
        v1, v2 = torch.randn(8, 3, 32, 32), torch.randn(8, 3, 32, 32)
        out = model(v1, v2)
        out.loss.backward()

        model.eval()
        features = model(v1).embedding  # [8, embed_dim]
    """

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_dims: Sequence[int] = (512, 128),
        temperature: float = 0.4,
        mu: float = 0.7,
        sigma: float = 0.5,
        low_resolution: bool = False,
        pretrained: bool = False,
    ):
        super().__init__()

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
            embed_dim = self.backbone(torch.zeros(1, 3, 224, 224)).shape[-1]
        self.embed_dim = embed_dim

        self.projector = _build_projector(embed_dim, list(projector_dims))
        self.adnce_loss = ADNCELoss(temperature=temperature, mu=mu, sigma=sigma)
        # Default recipe: constant-LR Adam (authors' code). Override with
        # ``model.optim = {...}``.
        self.optim = {
            "optimizer": {"type": "Adam", "lr": 1e-3},
            "scheduler": {"type": "ConstantLR", "factor": 1.0},
        }

    def forward(
        self,
        view1: Union[torch.Tensor, dict],
        view2: Optional[torch.Tensor] = None,
        stage: Optional[str] = None,
    ) -> Union[ADNCEOutput, dict]:
        """Run ADNCE on two views, or on a batch dict with a stage.

        Called as ``model(batch, stage="fit")`` (how
        :class:`~stable_pretraining.Module` calls it), it runs
        :func:`~stable_pretraining.forward.adnce` and returns its output dict,
        so the class trains with :class:`~stable_pretraining.Manager`. Called
        on image tensors it returns an :class:`ADNCEOutput`; with
        ``view2=None`` it only embeds ``view1`` (loss zero). The stage may also
        be passed positionally, ``model(batch, "fit")``, as callbacks such as
        :class:`~stable_pretraining.callbacks.OnlineProbe` do.
        """
        if isinstance(view2, str) and stage is None:
            stage, view2 = view2, None
        if isinstance(view1, dict) or stage is not None:
            if stage is None:
                raise ValueError(
                    "A batch dict needs a stage, e.g. model(batch, stage='fit')."
                )
            return adnce_forward(self, view1, stage)

        if view2 is None:
            embedding = self.backbone(view1)
            return ADNCEOutput(
                loss=torch.zeros((), device=embedding.device, dtype=embedding.dtype),
                embedding=embedding,
                projection=None,
            )

        h1 = self.backbone(view1)
        h2 = self.backbone(view2)
        z1 = self.projector(h1)
        z2 = self.projector(h2)
        return ADNCEOutput(
            loss=self.adnce_loss(z1, z2),
            embedding=torch.cat([h1, h2], dim=0),
            projection=torch.cat([z1, z2], dim=0),
        )
