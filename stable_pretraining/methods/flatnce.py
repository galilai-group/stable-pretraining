"""FlatNCE: contrastive learning with a self-normalized, negative-only objective.

SimCLR architecture (backbone + MLP projector, two augmented views) trained
with the FlatNCE objective instead of NT-Xent. FlatNCE drops the positive from
the partition function and divides it by its own detached value, so the loss
is identically one while its gradient trains the model.

References:
    Chen et al. "Simpler, Faster, Stronger: Breaking The log-K Curse On
    Contrastive Learners With FlatNCE." arXiv 2021.
    https://arxiv.org/abs/2107.01152

Example::

    from stable_pretraining.methods import FlatNCE
    import lightning as pl

    model = FlatNCE(encoder_name="resnet18", low_resolution=True)

    trainer = pl.Trainer(max_epochs=300)
    trainer.fit(model, dataloader)
"""

from dataclasses import dataclass
from typing import Optional, Sequence, Union

import torch
import torch.nn as nn
from transformers.utils import ModelOutput

from stable_pretraining import Module
from stable_pretraining.backbone import from_timm
from stable_pretraining.forward import flatnce as flatnce_forward
from stable_pretraining.losses import FlatNCELoss
from stable_pretraining.methods.simclr import _build_projector


@dataclass
class FlatNCEOutput(ModelOutput):
    """Output from FlatNCE forward pass.

    :ivar loss: FlatNCE loss (numerically 1 in train mode, 0 in eval mode)
    :ivar embedding: Backbone features [B, D] in eval mode, [2B, D] in train mode
    :ivar projection: Projector outputs [2B, P] (None in eval mode)
    """

    loss: torch.Tensor = None
    embedding: torch.Tensor = None
    projection: Optional[torch.Tensor] = None


class FlatNCE(Module):
    """FlatNCE: SimCLR architecture trained with the FlatNCE objective.

    Architecture:
        - **Backbone**: any feature extractor producing a flat [B, D] embedding
        - **Projector**: SimCLR MLP mapping features to the contrastive space
        - **Loss**: :class:`~stable_pretraining.losses.FlatNCELoss`

    The loss value is always one; monitor learning with probes, not the loss.

    :param encoder_name: timm model name (e.g. ``"resnet18"``) or a
        pre-instantiated ``nn.Module`` whose ``forward`` returns ``[B, D]``.
    :param projector_dims: Hidden + output dimensions of the MLP projector
        (default ``(2048, 2048, 256)``; the paper trains 256-d features).
    :param temperature: Cosine-similarity temperature (default 0.5, SimCLR's
        CIFAR value, from which the paper adapts its hyper-parameters).
    :param low_resolution: Adapt first conv for 32x32 inputs (CIFAR-style).
    :param pretrained: Load pretrained timm weights for the encoder.

    Example::

        model = FlatNCE("resnet18", low_resolution=True)
        model.optim = {"optimizer": {"type": "LARS", "lr": 5}}
        spt.Manager(trainer=trainer, module=model, data=data)()

        out = model(v1, v2)  # FlatNCEOutput
        out.loss.backward()
        model.eval()
        features = model(v1).embedding
    """

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_dims: Sequence[int] = (2048, 2048, 256),
        temperature: float = 0.5,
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
        self.flatnce_loss = FlatNCELoss(temperature=temperature)

    def forward(
        self,
        view1: Union[torch.Tensor, dict],
        view2: Optional[torch.Tensor] = None,
        stage: Optional[str] = None,
    ) -> Union[FlatNCEOutput, dict]:
        """Run FlatNCE on two views, or on a batch dict with a stage.

        Called as ``model(batch, stage="fit")`` (how
        :class:`~stable_pretraining.Module` steps call it) or
        ``model(batch, "fit")`` (how :class:`~stable_pretraining.OnlineProbe`
        calls it), it runs :func:`~stable_pretraining.forward.flatnce` and
        returns its output dict, so the class trains with
        :class:`~stable_pretraining.Manager`. Called on image tensors, it
        returns a :class:`FlatNCEOutput`; with ``view2=None`` it only embeds
        ``view1``.
        """
        if isinstance(view1, dict):
            if isinstance(view2, str) and stage is None:
                stage, view2 = view2, None
            if view2 is not None:
                raise ValueError("view2 must be omitted when passing a batch dict")
            if stage is None:
                raise ValueError(
                    "A batch dict needs a stage, e.g. model(batch, stage='fit')."
                )
            return flatnce_forward(self, view1, stage)

        if view2 is None:
            embedding = self.backbone(view1)
            return FlatNCEOutput(
                loss=torch.zeros((), device=embedding.device, dtype=embedding.dtype),
                embedding=embedding,
                projection=None,
            )

        h1 = self.backbone(view1)
        h2 = self.backbone(view2)
        z1 = self.projector(h1)
        z2 = self.projector(h2)
        loss = self.flatnce_loss(z1, z2)
        return FlatNCEOutput(
            loss=loss,
            embedding=torch.cat([h1, h2], dim=0),
            projection=torch.cat([z1, z2], dim=0),
        )
