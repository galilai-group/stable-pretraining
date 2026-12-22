"""RINCE: Robust InfoNCE for contrastive learning.

SimCLR architecture trained with the Robust InfoNCE objective, which is less
sensitive to noisy (false) positive views than InfoNCE.

References:
    Chuang et al. "Robust Contrastive Learning against Noisy Views."
    CVPR 2022. https://arxiv.org/abs/2201.04309
"""

from typing import Optional, Sequence, Union

import torch
import torch.nn as nn

from stable_pretraining.forward import simclr as simclr_forward
from stable_pretraining.losses import RINCELoss
from stable_pretraining.methods.simclr import SimCLR, SimCLROutput


class RINCE(SimCLR):
    """SimCLR architecture with the Robust InfoNCE objective.

    Identical to :class:`~stable_pretraining.methods.SimCLR` (backbone,
    projector, :class:`~stable_pretraining.methods.simclr.SimCLROutput`) except
    that ``simclr_loss`` is a :class:`~stable_pretraining.losses.RINCELoss`, so
    the ``spt.forward.simclr`` forward function and this class share the loss.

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

    def forward(
        self,
        view1: Union[torch.Tensor, dict],
        view2: Optional[Union[torch.Tensor, str]] = None,
        stage: Optional[str] = None,
    ) -> Union[SimCLROutput, dict]:
        """Run RINCE on two views, or on a batch dict with a stage.

        Called as ``model(batch, stage="fit")``, the way
        :class:`~stable_pretraining.Module` steps call it, it runs
        :func:`~stable_pretraining.forward.simclr` (which uses this class's
        ``RINCELoss``) on the batch dict, so the class trains with
        :class:`~stable_pretraining.Manager`. The stage may also be passed
        positionally, ``model(batch, "fit")``, as callbacks that wrap
        ``forward`` (e.g. ``OnlineProbe``) call it. Called on image tensors it
        behaves exactly like :meth:`SimCLR.forward`.

        :param view1: First augmented view ``[B, C, H, W]`` or a batch dict.
        :param view2: Second augmented view; ``None`` for embedding only.
        :param stage: Module stage; required with a batch dict.
        :return: :class:`~stable_pretraining.methods.simclr.SimCLROutput`, or
            the forward function's dict for a batch dict.
        """
        if isinstance(view1, dict):
            if stage is None and isinstance(view2, str):
                stage = view2
            if stage is None:
                raise ValueError(
                    "A batch dict needs a stage, e.g. model(batch, stage='fit')."
                )
            return simclr_forward(self, view1, stage)
        return super().forward(view1, view2)
