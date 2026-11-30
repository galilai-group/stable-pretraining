"""DIET: Datum Index as Target."""

from typing import Union

import torch
import torch.nn as nn

from stable_pretraining.backbone import from_timm
from stable_pretraining.forward import diet as diet_forward
from stable_pretraining.module import Module


class DIET(Module):
    """Learn image representations by predicting each sample's stable index.

    Args:
        encoder_name: A timm model name or a feature-extracting ``nn.Module``.
        num_samples: Number of examples in the training dataset; DIET creates
            one classifier output for each training example.
        label_smoothing: Cross-entropy label smoothing used for the index task.
        low_resolution: Adapt convolutional backbones for small images.
        pretrained: Load pretrained weights when ``encoder_name`` is a string.
        image_size: Square input size used to infer an injected encoder's output
            dimension.

    The training batch must provide stable ``sample_idx`` values. When called
    with a project batch dict, ``image`` and ``sample_idx`` are consumed and
    ``label`` is returned only for downstream evaluation callbacks.
    """

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "resnet18",
        num_samples: int = 50_000,
        label_smoothing: float = 0.8,
        low_resolution: bool = False,
        pretrained: bool = False,
        image_size: int = 224,
        optim: dict = None,
    ):
        super().__init__(**({"optim": optim} if optim is not None else {}))
        if num_samples < 1:
            raise ValueError("num_samples must be positive")
        if not 0.0 <= label_smoothing < 1.0:
            raise ValueError("label_smoothing must be in [0, 1)")

        if isinstance(encoder_name, str):
            self.backbone = from_timm(
                encoder_name,
                num_classes=0,
                low_resolution=low_resolution,
                pretrained=pretrained,
            )
        else:
            self.backbone = encoder_name

        self.num_samples = num_samples
        self.label_smoothing = label_smoothing
        self.embed_dim = self._infer_embed_dim(image_size)
        self.index_classifier = nn.Linear(self.embed_dim, num_samples, bias=False)

    def _infer_embed_dim(self, image_size: int) -> int:
        was_training = self.backbone.training
        self.backbone.eval()
        try:
            with torch.no_grad():
                dummy = torch.zeros(1, 3, image_size, image_size)
                embedding = self.backbone(dummy)
        finally:
            self.backbone.train(was_training)
        if embedding.ndim != 2:
            raise ValueError(
                "DIET backbone must return [batch, features], "
                f"got shape {tuple(embedding.shape)}"
            )
        return embedding.shape[-1]

    def forward(self, batch: dict, stage: str) -> dict:
        """Run the shared DIET forward function for a project batch."""
        return diet_forward(self, batch, stage)
