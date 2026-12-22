"""FroSSL: Frobenius Norm Minimization for Self-Supervised Learning.

Joint-embedding self-supervised learning that minimizes the log squared
Frobenius norm of each view's trace-normalized Gram matrix (an entropy
surrogate) and pulls every view toward the mean view.

References:
    Skean et al. "FroSSL: Frobenius Norm Minimization for Efficient Multiview
    Self-Supervised Learning." ECCV 2024. https://arxiv.org/abs/2310.02903

Example::

    import stable_pretraining as spt

    model = spt.FroSSL(
        "resnet18",
        projector_dims=(2048, 2048, 1024),
        invariance_weight=1.4,
        low_resolution=True,
    )
    model.optim = {"optimizer": {"type": "SGD", "lr": 0.03, "momentum": 0.9}}
    spt.Manager(trainer=trainer, module=model, data=data)()
"""

from dataclasses import dataclass
from typing import Optional, Sequence, Union

import torch
import torch.nn as nn
from transformers.utils import ModelOutput

from stable_pretraining import Module
from stable_pretraining.backbone import from_timm
from stable_pretraining.forward import frossl as frossl_forward
from stable_pretraining.losses import FroSSLLoss


@dataclass
class FroSSLOutput(ModelOutput):
    """Output from FroSSL forward pass.

    :ivar loss: FroSSL loss (0 in eval mode)
    :ivar embedding: Backbone features [B, D] in eval mode, [V*B, D] in train mode
    :ivar projection: Projector outputs [V*B, P] (None in eval mode)
    """

    loss: torch.Tensor = None
    embedding: torch.Tensor = None
    projection: Optional[torch.Tensor] = None


def _frossl_projector(in_dim: int, dims: Sequence[int]) -> nn.Module:
    """Authors' projector: (Linear -> BN -> ReLU) x (len(dims) - 1) -> Linear."""
    if len(dims) < 1:
        raise ValueError("projector_dims must contain at least the output dim")
    layers = []
    prev = in_dim
    for dim in dims[:-1]:
        layers += [nn.Linear(prev, dim), nn.BatchNorm1d(dim), nn.ReLU()]
        prev = dim
    layers.append(nn.Linear(prev, dims[-1]))
    return nn.Sequential(*layers)


class FroSSL(Module):
    """FroSSL: multiview Frobenius-norm joint-embedding learning.

    :param encoder_name: timm model name or pre-built ``nn.Module`` returning
        ``[B, D]`` features.
    :param projector_dims: Hidden + output dimensions of the projector
        (default ``(2048, 2048, 1024)``, the authors' CIFAR recipe).
    :param invariance_weight: Weight of the mean-view invariance term
        (default 1.0, the authors' default).
    :param low_resolution: Adapt first conv for low-res input.
    :param pretrained: Load pretrained timm weights.

    Note:
        Called as ``model(batch, stage="fit")`` (or ``model(batch, "fit")``)
        it runs :func:`~stable_pretraining.forward.frossl`, so it trains with
        :class:`~stable_pretraining.Manager` on two or more views.
        Introduced by Skean et al. :cite:`skean2024frossl`.
    """

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_dims: Sequence[int] = (2048, 2048, 1024),
        invariance_weight: float = 1.0,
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

        self.projector = _frossl_projector(embed_dim, list(projector_dims))
        self.frossl_loss = FroSSLLoss(invariance_weight=invariance_weight)

    def forward(
        self,
        view1: Union[torch.Tensor, Sequence[torch.Tensor], dict],
        view2: Optional[Union[torch.Tensor, str]] = None,
        stage: Optional[str] = None,
    ) -> Union[FroSSLOutput, dict]:
        """Run FroSSL on views, or on a batch dict with a stage.

        :param view1: First view ``[B, C, H, W]``, a list of two or more
            aligned views, or a batch dict (then the stage is required, given
            as ``stage=`` or positionally).
        :param view2: Second view. If ``None`` and ``view1`` is a tensor, only
            the backbone embedding is returned (eval mode).
        :param stage: Stage passed to the forward function for batch dicts.
        :return: :class:`FroSSLOutput`, or the forward function's dict.
        """
        if isinstance(view1, dict):
            if stage is None:
                stage = view2 if isinstance(view2, str) else None
            if stage is None:
                raise ValueError(
                    "A batch dict needs a stage, e.g. model(batch, stage='fit')."
                )
            return frossl_forward(self, view1, stage)

        if isinstance(view1, (list, tuple)):
            views = list(view1)
        elif view2 is None:
            embedding = self.backbone(view1)
            return FroSSLOutput(
                loss=torch.zeros((), device=embedding.device, dtype=embedding.dtype),
                embedding=embedding,
                projection=None,
            )
        else:
            views = [view1, view2]

        embeddings = [self.backbone(view) for view in views]
        projections = [self.projector(embedding) for embedding in embeddings]
        return FroSSLOutput(
            loss=self.frossl_loss(projections),
            embedding=torch.cat(embeddings, dim=0),
            projection=torch.cat(projections, dim=0),
        )
