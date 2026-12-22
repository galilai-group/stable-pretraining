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
    output.loss.backward()
    model.eval()
    features = model(view1).embedding
"""

from dataclasses import dataclass
from typing import Optional, Sequence, Union

import torch
import torch.nn as nn
from transformers.utils import ModelOutput

from stable_pretraining import Module
from stable_pretraining.backbone import BatchNorm1dNoBias, from_timm
from stable_pretraining.forward import dcl
from stable_pretraining.losses import DCLLoss


@dataclass
class DCLOutput(ModelOutput):
    """Output from DCL forward pass.

    Attributes:
        loss: Decoupled contrastive loss (zero for a single-view call; absent
            for batch-dictionary calls outside training).
        embedding: Backbone features [B, D] for a single view or [2B, D]
            for two views.
        projection: Projector outputs [2B, P], or None for a single view.
        label: Labels aligned with the embeddings, if present in the batch.
    """

    loss: torch.Tensor = None
    embedding: torch.Tensor = None
    projection: Optional[torch.Tensor] = None
    label: Optional[torch.Tensor] = None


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


class DCL(Module):
    """DCL: decoupled contrastive learning with a shared encoder and projector.

    Args:
        encoder_name: timm model name or a pre-instantiated nn.Module whose
            forward returns a [B, D] tensor.
        projector_dims: Hidden and output dimensions of the projection MLP.
            Default is (2048, 2048, 256).
        temperature: Temperature for the DCL loss. Default is 0.1.
        low_resolution: Adapt the encoder for small images (CIFAR-style).
        pretrained: Load pretrained timm weights for a named encoder.
    """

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

    def forward(
        self,
        view1: Union[torch.Tensor, dict],
        view2: Optional[Union[torch.Tensor, str]] = None,
        stage: Optional[str] = None,
    ) -> DCLOutput:
        """Run DCL on two views, on a single view, or on a batch dict with a stage.

        Called as ``model(batch, stage="fit")`` or ``model(batch, "fit")`` (the
        way :class:`~stable_pretraining.Module` steps and
        :class:`~stable_pretraining.callbacks.OnlineProbe` call it), it runs
        :func:`~stable_pretraining.forward.dcl` on the batch dict, so the class
        trains with :class:`~stable_pretraining.Manager`.

        Args:
            view1: First augmented view [B, C, H, W] (or the single view to
                embed), or a batch dictionary.
            view2: Second augmented view [B, C, H, W]; ``None`` embeds ``view1``
                only (zero loss). For dictionary calls, may carry the stage.
            stage: Runtime stage, required for dictionary calls.

        Returns:
            :class:`DCLOutput` with the loss, backbone embeddings and
            projections (``projection`` is ``None`` for a single view).

        Raises:
            TypeError: If the input is neither a tensor nor a dictionary, or
                the second view of a tensor call is not a tensor.
            ValueError: If a dictionary call has no stage.
        """
        if isinstance(view1, dict):
            if stage is None and isinstance(view2, str):
                stage = view2
            if stage is None:
                raise ValueError(
                    "A batch dict needs a stage, e.g. model(batch, stage='fit')."
                )
            return DCLOutput(**dcl(self, view1, stage))
        if not torch.is_tensor(view1):
            raise TypeError("Expected an image tensor or batch dictionary")

        if view2 is None:
            embedding = self.backbone(view1)
            return DCLOutput(
                loss=torch.zeros((), device=embedding.device, dtype=embedding.dtype),
                embedding=embedding,
                projection=None,
            )
        if not torch.is_tensor(view2):
            raise TypeError("The second view must be a tensor")

        h1 = self.backbone(view1)
        h2 = self.backbone(view2)
        z1 = self.projector(h1)
        z2 = self.projector(h2)
        return DCLOutput(
            loss=self.dcl_loss(z1, z2),
            embedding=torch.cat([h1, h2], dim=0),
            projection=torch.cat([z1, z2], dim=0),
        )
