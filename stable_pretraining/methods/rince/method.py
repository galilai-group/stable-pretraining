"""RINCE: Robust InfoNCE for contrastive learning.

SimCLR architecture trained with the Robust InfoNCE objective, which is less
sensitive to noisy (false) positive views than InfoNCE.

References:
    Chuang et al. "Robust Contrastive Learning against Noisy Views."
    CVPR 2022. https://arxiv.org/abs/2201.04309
"""

from typing import Sequence, Union

import torch.nn as nn

from stable_pretraining.methods.simclr import SimCLR

from .loss import RINCELoss
from .meta import META

__all__ = ["RINCE"]


class RINCE(SimCLR):
    """SimCLR architecture with the Robust InfoNCE objective :cite:`chuang2022robust`.

    Identical to :class:`~stable_pretraining.methods.SimCLR` (backbone,
    projector, forward function :func:`~stable_pretraining.forward.simclr`)
    except that ``simclr_loss`` is a :class:`~stable_pretraining.losses.RINCELoss`.

    :param encoder_name: timm model name or a pre-instantiated ``nn.Module``
        returning ``[B, D]`` features.
    :param projector_dims: Hidden + output dimensions of the MLP projector.
    :param temperature: Temperature on cosine similarities (0.5, as in the
        paper's CIFAR-10 setup).
    :param q: Robustness exponent in ``(0, 1]`` (0.1 in the paper's SimCLR
        setup and the official code).
    :param lam: Weight on the partition term (0.01 for all vision experiments
        in the paper).
    :param low_resolution: Adapt the first conv for 32x32 inputs (CIFAR-style).
    :param pretrained: Load pretrained timm weights for the encoder.
    """

    meta = META

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_dims: Sequence[int] = (2048, 2048, 256),
        temperature: float = 0.5,
        q: float = 0.1,
        lam: float = 0.01,
        low_resolution: bool = False,
        pretrained: bool = False,
    ):
        super().__init__(
            encoder_name=encoder_name,
            projector_dims=projector_dims,
            temperature=temperature,
            low_resolution=low_resolution,
            pretrained=pretrained,
        )

        self.simclr_loss = RINCELoss(
            temperature=temperature,
            q=q,
            lam=lam,
        )
