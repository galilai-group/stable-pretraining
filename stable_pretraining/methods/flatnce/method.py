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

from typing import Sequence, Union

import torch
import torch.nn as nn

from stable_pretraining.backbone import from_timm
from stable_pretraining.methods._base import Method, MethodOutput
from stable_pretraining.methods._common import _build_projector

from .forward import flatnce
from .loss import FlatNCELoss
from .meta import META

__all__ = ["FlatNCE", "FlatNCEOutput"]


#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
FlatNCEOutput = MethodOutput


class FlatNCE(Method):
    """FlatNCE: SimCLR architecture trained with the FlatNCE objective :cite:`chen2021flatnce`.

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

        out = model(v1, v2)  # MethodOutput
        out.loss.backward()
        model.eval()
        features = model(v1).embedding
    """

    forward_fn = flatnce
    meta = META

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
