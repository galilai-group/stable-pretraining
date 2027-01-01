"""DCL: Decoupled Contrastive Learning.

Uses two augmented views and a contrastive loss whose denominator contains
only negative pairs.

References:
    Yeh et al. "Decoupled Contrastive Learning." ECCV 2022.
    https://arxiv.org/abs/2110.06848

Example::

    import torch
    import stable_pretraining as spt

    model = spt.DCL(encoder_name="resnet18", low_resolution=True)
    view1 = torch.randn(4, 3, 32, 32)
    view2 = torch.randn(4, 3, 32, 32)
    output = model(view1, view2)
    batch = {
        "views": [
            {"image": view1},
            {"image": view2},
        ]
    }
    output = model(batch, stage="fit")
    output["loss"].backward()
    model.eval()
    features = model(view1).embedding
"""

from typing import Sequence, Union

import torch
import torch.nn as nn

from stable_pretraining.backbone import BatchNorm1dNoBias, from_timm
from stable_pretraining.methods._base import Method, MethodOutput

from .forward import dcl
from .loss import DCLLoss
from .meta import META

__all__ = ["DCL", "DCLOutput"]


#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
DCLOutput = MethodOutput


def _build_projector(in_dim: int, hidden_dims: Sequence[int]) -> nn.Module:
    """Build a projection MLP with a final bias-free batch normalization.

    Args:
        in_dim: Backbone output dimension.
        hidden_dims: Hidden and output dimensions of the projection MLP.

    Returns:
        Projection network mapping backbone features to the contrastive space.

    Raises:
        ValueError: If hidden_dims is empty.
    """
    if len(hidden_dims) < 1:
        raise ValueError("hidden_dims must contain at least one entry (the output dim)")
    layers = []
    prev = in_dim
    for i, dim in enumerate(hidden_dims):
        layers.append(nn.Linear(prev, dim, bias=False))
        if i == len(hidden_dims) - 1:
            layers.append(BatchNorm1dNoBias(dim))
        else:
            layers.append(nn.BatchNorm1d(dim))
            layers.append(nn.ReLU(inplace=True))
        prev = dim
    return nn.Sequential(*layers)


class DCL(Method):
    """DCL: decoupled contrastive learning with a shared encoder and projector :cite:`yeh2022decoupled`.

    Args:
        encoder_name: timm model name or a pre-instantiated nn.Module whose
            forward returns a [B, D] tensor.
        projector_dims: Hidden and output dimensions of the projection MLP.
            Default is (2048, 2048, 256).
        temperature: Temperature for the DCL loss. Default is 0.1.
        low_resolution: Adapt the encoder for small images (CIFAR-style).
        pretrained: Load pretrained timm weights for a named encoder.
    """

    forward_fn = dcl
    meta = META

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_dims: Sequence[int] = (2048, 2048, 256),
        temperature: float = 0.1,
        low_resolution: bool = False,
        pretrained: bool = False,
    ) -> None:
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
            dummy = torch.zeros(1, 3, 224, 224)
            self.embed_dim = self.backbone(dummy).shape[-1]

        self.projector = _build_projector(self.embed_dim, list(projector_dims))
        self.dcl_loss = DCLLoss(temperature=temperature)
