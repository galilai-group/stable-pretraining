"""MoCo v2: Momentum Contrast (CNN-style with queue).

Memory-bank contrastive: a momentum encoder produces "key" features that
are pushed onto a FIFO queue; the student "query" is contrasted (InfoNCE)
against the latest queue. Distinct from MoCo v3 (no queue, ViT-tuned).

References:
    Chen et al. "Improved Baselines with Momentum Contrastive Learning."
    arXiv 2020. https://arxiv.org/abs/2003.04297
"""

from typing import Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from stable_pretraining.backbone import TeacherStudentWrapper, from_timm
from stable_pretraining.callbacks.queues import UnsortedQueue
from stable_pretraining.methods._base import Method, MethodOutput
from stable_pretraining.methods._common import _projector

from .forward import mocov2
from .meta import META

__all__ = ["MoCov2", "MoCov2Output"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
MoCov2Output = MethodOutput


class MoCov2(Method):
    """MoCo v2 with a fixed-size FIFO queue of momentum-encoder keys :cite:`chen2020improved`.

    Runs :func:`~stable_pretraining.forward.mocov2`: ``view1`` is the query
    (online encoder) and ``view2`` the key (momentum encoder). Use
    :class:`~stable_pretraining.callbacks.TeacherStudentCallback` (added by
    :class:`~stable_pretraining.Manager`) to update the momentum encoder.

    :param encoder_name: timm model name or pre-built ``nn.Module``.
    :param projector_dims: ``(hidden, output)`` for the 2-layer head
        (default ``(2048, 128)``; matches MoCo v2's ResNet50 recipe).
    :param queue_length: FIFO key queue size (default 65536).
    :param temperature: InfoNCE temperature (default 0.2).
    :param ema_decay_start: Initial momentum (default 0.999, paper).
    :param ema_decay_end: Final momentum (default 0.999).
    :param low_resolution: Adapt first conv for low-res input.
    :param pretrained: Load pretrained timm weights.

    Example::

        model = MoCov2("resnet18", low_resolution=True, queue_length=4096)
        out = model(view1, view2)  # train mode: loss, embedding, queries, keys
        out.loss.backward()

        model.eval()
        features = model(view1).embedding  # momentum-encoder features
    """

    forward_fn = mocov2
    meta = META

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_dims: Sequence[int] = (2048, 128),
        queue_length: int = 65536,
        temperature: float = 0.2,
        ema_decay_start: float = 0.999,
        ema_decay_end: float = 0.999,
        low_resolution: bool = False,
        pretrained: bool = False,
    ):
        super().__init__()
        if isinstance(encoder_name, str):
            base = from_timm(
                encoder_name,
                num_classes=0,
                low_resolution=low_resolution,
                pretrained=pretrained,
            )
        else:
            base = encoder_name

        with torch.no_grad():
            embed_dim = base(torch.zeros(1, 3, 224, 224)).shape[-1]
        self.embed_dim = embed_dim
        self.temperature = temperature

        proj_hidden, proj_out = projector_dims
        self.backbone = TeacherStudentWrapper(
            base,
            warm_init=True,
            base_ema_coefficient=ema_decay_start,
            final_ema_coefficient=ema_decay_end,
        )
        self.projector = TeacherStudentWrapper(
            _projector(embed_dim, proj_hidden, proj_out),
            warm_init=True,
            base_ema_coefficient=ema_decay_start,
            final_ema_coefficient=ema_decay_end,
        )
        # A full queue of random unit vectors, so the first steps have negatives.
        self.queue = UnsortedQueue(
            max_length=queue_length, shape=(proj_out,), dtype=torch.float32
        )
        with torch.no_grad():
            self.queue.append(F.normalize(torch.randn(queue_length, proj_out), dim=-1))
