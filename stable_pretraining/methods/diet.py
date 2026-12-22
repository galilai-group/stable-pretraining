"""DIET: Datum Index as Target.

Self-supervised learning without a projector, a second view or a teacher:
every training image is its own class. A bias-free linear classifier on top of
the backbone predicts each image's stable dataset index, trained with a
label-smoothed cross-entropy.

References:
    Balestriero. "Unsupervised Learning on a DIET: Datum IndEx as Target Free
    of Self-Supervision, Reconstruction, Projector Head." 2023.
    https://arxiv.org/abs/2302.10260
"""

from dataclasses import dataclass
from typing import Optional, Union

import torch
import torch.nn as nn
from transformers.utils import ModelOutput

from stable_pretraining import Module
from stable_pretraining.backbone import from_timm
from stable_pretraining.forward import _diet_index_loss
from stable_pretraining.forward import diet as diet_forward


@dataclass
class DIETOutput(ModelOutput):
    """Output from DIET forward pass.

    :ivar loss: Label-smoothed index cross-entropy (0 in eval mode)
    :ivar embedding: Backbone features [B, D]
    :ivar logits: Index-classifier logits [B, num_samples] (None in eval mode)
    """

    loss: torch.Tensor = None
    embedding: torch.Tensor = None
    logits: Optional[torch.Tensor] = None


class DIET(Module):
    """DIET: predict each training image's dataset index.

    The paper's CIFAR-100 recipe uses ``encoder_name="resnet18",
    low_resolution=True``, ``num_samples=50_000`` and label smoothing 0.8,
    trained with AdamW (lr 1e-3, weight decay 0.05).

    :param encoder_name: timm model name or pre-built ``nn.Module`` returning
        ``[B, D]`` features.
    :param num_samples: Number of training examples; the index classifier has
        one output per example (default 50,000, CIFAR).
    :param label_smoothing: Cross-entropy label smoothing (default 0.8).
    :param low_resolution: Adapt first conv for low-res input.
    :param pretrained: Load pretrained timm weights.

    Example:
        ::

            model = DIET("resnet18", num_samples=50_000, low_resolution=True)
            model.optim = {
                "optimizer": {"type": "AdamW", "lr": 1e-3, "weight_decay": 0.05}
            }
            spt.Manager(trainer=trainer, module=model, data=data)()

            # Called directly: images and their dataset indices
            out = model(images, sample_idx)
            out.loss.backward()
            features = model(images).embedding  # eval: no loss
    """

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        num_samples: int = 50_000,
        label_smoothing: float = 0.8,
        low_resolution: bool = False,
        pretrained: bool = False,
    ):
        super().__init__()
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

        with torch.no_grad():
            embed_dim = self.backbone(torch.zeros(1, 3, 224, 224)).shape[-1]
        self.embed_dim = embed_dim

        self.num_samples = num_samples
        self.label_smoothing = label_smoothing
        self.index_classifier = nn.Linear(embed_dim, num_samples, bias=False)

    def forward(
        self,
        images: Union[torch.Tensor, dict],
        sample_idx: Optional[torch.Tensor] = None,
        stage: Optional[str] = None,
    ) -> Union[DIETOutput, dict]:
        """Run DIET on images and their dataset indices, or on a batch dict.

        Called as ``model(batch, stage="fit")``, the way
        :class:`~stable_pretraining.Module` training and validation steps call
        it, it runs :func:`~stable_pretraining.forward.diet` on the batch dict
        and returns its output dict, so the class trains with
        :class:`~stable_pretraining.Manager`. The stage may also be passed
        positionally, ``model(batch, "fit")``, as callbacks that wrap
        ``forward`` (e.g. ``OnlineProbe``) call it. Called on an image tensor,
        it returns a ``DIETOutput``; with ``sample_idx=None`` it only embeds
        the images.
        """
        if isinstance(images, dict):
            if isinstance(sample_idx, str):
                stage = sample_idx
            if stage is None:
                raise ValueError(
                    "A batch dict needs a stage, e.g. model(batch, stage='fit')."
                )
            return diet_forward(self, images, stage)

        embedding = self.backbone(images)
        if sample_idx is None:
            return DIETOutput(
                loss=torch.zeros((), device=embedding.device, dtype=embedding.dtype),
                embedding=embedding,
                logits=None,
            )

        logits, loss = _diet_index_loss(self, embedding, sample_idx)
        return DIETOutput(loss=loss, embedding=embedding, logits=logits)
