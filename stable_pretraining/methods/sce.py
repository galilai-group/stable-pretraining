from dataclasses import dataclass
from typing import Optional, Sequence, Union

import torch
import torch.nn as nn

from stable_pretraining.forward import sce as sce_forward
from transformers.utils import ModelOutput
from stable_pretraining.methods.mocov2 import MoCov2
from stable_pretraining.losses.sce import SCELoss


@dataclass
class SCEOutput(ModelOutput):
    """Output container for SCE training and evaluation."""

    loss: torch.Tensor = None
    embedding: torch.Tensor = None
    queries: Optional[torch.Tensor] = None
    keys: Optional[torch.Tensor] = None
    label: Optional[torch.Tensor] = None


class SCE(MoCov2):
    """Similarity Contrastive Estimation SSL method.

    Uses a queue of momentum-teacher key embeddings from previous
    training batches. Under DDP, teacher keys are gathered across
    all ranks before being enqueued, so every rank maintains the
    same global queue rather than a GPU-local queue.

    Equal per-rank training batch sizes are required for DDP.

    Reference:
        https://arxiv.org/abs/2111.14585
    """

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "resnet18",
        projector_dims: Sequence[int] = (2048, 128),
        queue_length: int = 65536,
        temperature: float = 0.2,
        target_temperature: float = 0.05,
        lambda_weight: float = 0.5,
        ema_decay_start: float = 0.999,
        ema_decay_end: float = 0.999,
        low_resolution: bool = False,
        pretrained: bool = False,
        optim: Optional[dict] = None,
    ):
        super().__init__(
            encoder_name=encoder_name,
            projector_dims=projector_dims,
            queue_length=queue_length,
            temperature=temperature,
            ema_decay_start=ema_decay_start,
            ema_decay_end=ema_decay_end,
            low_resolution=low_resolution,
            pretrained=pretrained,
        )

        if optim is not None:
            self.optim = optim

        # Connect SCE loss function
        self.sce_loss = SCELoss(
            temperature=temperature,
            target_temperature=target_temperature,
            lambda_weight=lambda_weight,
        )

    def forward(
        self,
        view1: Union[torch.Tensor, dict],
        view2: Optional[torch.Tensor] = None,
        stage: Optional[str] = None,
    ) -> SCEOutput:
        if isinstance(view1, dict):
            batch = view1
        else:
            batch = {"view1": view1}

            if view2 is not None:
                batch["view2"] = view2

            # Preserve direct single-tensor feature extraction.
            if view2 is None and stage is None:
                stage = "predict"

        output = sce_forward(self, batch, stage)

        return SCEOutput(**output)
