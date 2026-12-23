"""NNCLR: Nearest-Neighbor Contrastive Learning of Visual Representations.

Replaces a SimCLR positive with the nearest neighbour of the anchor's
projection in a queue of past projections. Acts as a soft sampler that
brings semantically similar but different instances together.

References:
    Dwibedi et al. "With a Little Help from My Friends: Nearest-Neighbor
    Contrastive Learning of Visual Representations." ICCV 2021.
    https://arxiv.org/abs/2104.14548
"""

from typing import Sequence, Union

import torch
import torch.nn as nn

from stable_pretraining.backbone import from_timm
from stable_pretraining.callbacks.queues import UnsortedQueue
from stable_pretraining.losses import NTXEntLoss
from stable_pretraining.methods._base import Method, MethodOutput

from .forward import nnclr
from .meta import META

__all__ = ["NNCLR", "NNCLROutput"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
NNCLROutput = MethodOutput


def _projector(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim, bias=False),
        nn.BatchNorm1d(hidden_dim),
        nn.ReLU(inplace=True),
        nn.Linear(hidden_dim, hidden_dim, bias=False),
        nn.BatchNorm1d(hidden_dim),
        nn.ReLU(inplace=True),
        nn.Linear(hidden_dim, out_dim, bias=False),
        nn.BatchNorm1d(out_dim),
    )


def _predictor(in_dim: int, hidden_dim: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim, bias=False),
        nn.BatchNorm1d(hidden_dim),
        nn.ReLU(inplace=True),
        nn.Linear(hidden_dim, in_dim),
    )


class NNCLR(Method):
    """NNCLR: SimCLR with a nearest-neighbour queue :cite:`dwibedi2021little`.

    Runs :func:`~stable_pretraining.forward.nnclr` with the class's own
    ``queue`` of past first-view projections, so it trains with or without a
    Trainer (no ``OnlineQueue`` callback is needed).

    :param encoder_name: timm model name or pre-built ``nn.Module``.
    :param projector_dims: ``(hidden, output)`` for the projector
        (default ``(2048, 256)``).
    :param predictor_hidden_dim: Predictor hidden dim (default 4096).
    :param queue_length: Number of past projections to keep for the NN lookup
        (default 16384).
    :param temperature: NT-Xent temperature (default 0.1).
    :param low_resolution: Adapt first conv for low-res input.
    :param pretrained: Load pretrained timm weights.
    """

    forward_fn = nnclr
    meta = META

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_dims: Sequence[int] = (2048, 256),
        predictor_hidden_dim: int = 4096,
        queue_length: int = 16384,
        temperature: float = 0.1,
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

        proj_hidden, proj_out = projector_dims
        self.projector = _projector(embed_dim, proj_hidden, proj_out)
        self.predictor = _predictor(proj_out, predictor_hidden_dim)
        self.queue = UnsortedQueue(
            max_length=queue_length, shape=(proj_out,), dtype=torch.float32
        )
        self.nnclr_loss = NTXEntLoss(temperature=temperature)
