"""DirectCLR: contrastive learning on a fixed encoder subspace.

Reference: Jing et al., ICLR 2022. https://arxiv.org/abs/2110.09348
"""

from dataclasses import dataclass
from itertools import chain
from typing import Optional, Union

import torch
from torch import nn
from transformers.utils import ModelOutput

from ..backbone import from_timm
from ..forward import directclr as directclr_forward
from ..losses import CLIPLoss
from ..module import Module


@dataclass
class DirectCLROutput(ModelOutput):
    """Output from DirectCLR forward pass.

    :ivar loss: Symmetric cross-view InfoNCE loss (0 in eval mode)
    :ivar embedding: Full backbone features [B, D] in eval mode, [2B, D] in train mode
    :ivar projection: Leading ``subspace_dim`` coordinates [2B, d0] (None in eval mode)
    """

    loss: torch.Tensor = None
    embedding: torch.Tensor = None
    projection: Optional[torch.Tensor] = None


class DirectCLR(Module):
    """Apply symmetric cross-view InfoNCE to fixed leading feature coordinates.

    Args:
        encoder_name: timm model name or an image encoder returning flat features.
        subspace_dim: Positive number of leading coordinates used by the loss.
        temperature: Positive finite contrastive temperature.
        low_resolution: Adapt timm encoders for low-resolution images.
        pretrained: Load pretrained timm encoder weights.

    Note:
        ``model(view1, view2)`` returns a :class:`DirectCLROutput`;
        ``model(view1)`` only embeds. ``model(batch, stage="fit")`` (also
        ``model(batch, "fit")``) runs :func:`~stable_pretraining.forward.directclr`
        on a batch dict, so the class trains with
        :class:`~stable_pretraining.Manager`.
    """

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "resnet50",
        subspace_dim: int = 360,
        temperature: float = 0.1,
        low_resolution: bool = False,
        pretrained: bool = False,
    ) -> None:
        if isinstance(subspace_dim, bool) or not isinstance(subspace_dim, int):
            raise ValueError("subspace_dim must be a positive integer")
        if subspace_dim < 1:
            raise ValueError("subspace_dim must be a positive integer")
        if not isinstance(encoder_name, (str, nn.Module)):
            raise TypeError("encoder_name must be a timm name or torch.nn.Module")
        super().__init__()
        self.directclr_loss = CLIPLoss(temperature)
        self.backbone = (
            from_timm(
                encoder_name,
                num_classes=0,
                low_resolution=low_resolution,
                pretrained=pretrained,
            )
            if isinstance(encoder_name, str)
            else encoder_name
        )
        tensor = next(
            (
                t
                for t in chain(self.backbone.parameters(), self.backbone.buffers())
                if t.is_floating_point()
            ),
            torch.empty(0),
        )
        image_size = getattr(
            getattr(self.backbone, "patch_embed", None), "img_size", (224, 224)
        )
        if low_resolution:
            image_size = (32, 32)
        if isinstance(image_size, int):
            image_size = (image_size, image_size)
        states = [(module, module.training) for module in self.backbone.modules()]
        # Shape discovery must not update BN buffers or consume the caller's RNG.
        devices = [tensor.device.index] if tensor.device.type == "cuda" else []
        try:
            self.backbone.eval()
            with torch.no_grad(), torch.random.fork_rng(devices=devices):
                features = self.backbone(
                    torch.zeros(
                        1, 3, *image_size, device=tensor.device, dtype=tensor.dtype
                    )
                )
        finally:
            for module, training in states:
                module.training = training
        if not isinstance(features, torch.Tensor) or features.ndim != 2:
            raise ValueError("encoder must return flat [B, D] features")
        self.embed_dim = features.shape[1]
        if not subspace_dim <= self.embed_dim:
            raise ValueError("subspace_dim must not exceed the encoder feature width")
        self.subspace_dim = subspace_dim

    def forward(
        self,
        view1: Union[torch.Tensor, dict],
        view2: Optional[Union[torch.Tensor, str]] = None,
        stage: Optional[str] = None,
    ) -> Union[DirectCLROutput, dict]:
        """Run DirectCLR on two views, or on a batch dict with a stage.

        Args:
            view1: First augmented view [B, C, H, W] (or the single view at
                eval), or a batch dict as produced by the data pipeline.
            view2: Second augmented view [B, C, H, W]. If ``None``, only the
                full backbone embedding of ``view1`` is returned. With a batch
                dict, may carry the stage positionally (``model(batch, "fit")``).
            stage: Stage name when ``view1`` is a batch dict.

        Returns:
            :class:`DirectCLROutput` for tensor inputs; the output dict of
            :func:`~stable_pretraining.forward.directclr` for a batch dict.
        """
        if isinstance(view1, dict):
            # Module steps call ``model(batch, stage=...)``; callbacks such as
            # OnlineProbe call ``forward(batch, stage)`` positionally.
            if stage is None and isinstance(view2, str):
                stage = view2
            if stage is None:
                raise ValueError(
                    "A batch dict needs a stage, e.g. model(batch, stage='fit')."
                )
            return directclr_forward(self, view1, stage)

        if view2 is None:
            embedding = self.backbone(view1)
            return DirectCLROutput(
                loss=torch.zeros((), device=embedding.device, dtype=embedding.dtype),
                embedding=embedding,
                projection=None,
            )

        h1 = self.backbone(view1)
        h2 = self.backbone(view2)
        z1 = h1[:, : self.subspace_dim]
        z2 = h2[:, : self.subspace_dim]
        loss = self.directclr_loss(z1, z2)
        return DirectCLROutput(
            loss=loss,
            embedding=torch.cat([h1, h2], dim=0),
            projection=torch.cat([z1, z2], dim=0),
        )
