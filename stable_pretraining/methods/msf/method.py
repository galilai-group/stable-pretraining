"""MSF: Mean Shift for Self-Supervised Learning.

The student predicts the EMA teacher embedding of the target view, but instead
of matching only that one target it is pulled toward the mean of the target's k
nearest neighbours in a memory bank of past teacher embeddings. As in the paper,
the loss is asymmetric: the first view is the query, the second view is the
target, and the target is added to the bank before the neighbour search. Under
DDP the targets of all ranks are gathered before they are enqueued, so every
rank holds the same global bank.

References:
    Koohpayegani et al. "Mean Shift for Self-Supervised Learning." ICCV 2021.
    https://arxiv.org/abs/2105.07269
"""

from typing import Sequence, Union

import torch
import torch.nn as nn

from stable_pretraining.backbone import TeacherStudentWrapper, from_timm
from stable_pretraining.callbacks.queues import UnsortedQueue
from stable_pretraining.methods._base import Method, MethodOutput
from stable_pretraining.methods._common import _byol_mlp

from .forward import msf
from .loss import MSFLoss
from .meta import META

__all__ = ["MSF", "MSFOutput"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
MSFOutput = MethodOutput


class MSF(Method):
    """MSF: BYOL with a k-nearest-neighbour target from a memory bank :cite:`koohpayegani2021mean`.

    The loss is asymmetric: ``view1`` is the query (the paper uses the strong
    augmentation for it) and ``view2`` is the target (weak augmentation). Under
    DDP the targets of all ranks are gathered before they are enqueued, so the
    memory bank is global and identical on every rank.

    :param encoder_name: timm model name or pre-built ``nn.Module``.
    :param projector_dims: ``(hidden, output)`` for the projector (default
        ``(4096, 512)``, as in the paper).
    :param predictor_hidden_dim: Predictor hidden dim (default 4096).
    :param queue_length: Memory bank size (default 128000; the paper reports
        that 128k works as well as its main 1.024M bank).
    :param topk: Number of nearest neighbours (default 5).
    :param ema_decay_start: Initial EMA decay (default 0.99).
    :param ema_decay_end: Final EMA decay (default 0.99: the paper keeps the
        momentum constant; use 1.0 for a BYOL-style cosine increase).
    :param low_resolution: Adapt first conv for low-res input.
    :param pretrained: Load pretrained timm weights.

    Note:
        Use :class:`~stable_pretraining.callbacks.TeacherStudentCallback`
        to drive teacher EMA updates during training (``spt.Manager`` adds it).

    Example:
        ::

            model = MSF("resnet50", projector_dims=(4096, 512), topk=5)
            model.optim = {"optimizer": {"type": "SGD", "lr": 0.05, "momentum": 0.9}}
            spt.Manager(trainer=trainer, module=model, data=data)()
    """

    forward_fn = msf
    meta = META

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_dims: Sequence[int] = (4096, 512),
        predictor_hidden_dim: int = 4096,
        queue_length: int = 128000,
        topk: int = 5,
        ema_decay_start: float = 0.99,
        ema_decay_end: float = 0.99,
        low_resolution: bool = False,
        pretrained: bool = False,
    ):
        super().__init__()

        if isinstance(encoder_name, str):
            base_backbone = from_timm(
                encoder_name,
                num_classes=0,
                low_resolution=low_resolution,
                pretrained=pretrained,
            )
        else:
            base_backbone = encoder_name

        with torch.no_grad():
            embed_dim = base_backbone(torch.zeros(1, 3, 224, 224)).shape[-1]
        self.embed_dim = embed_dim

        if len(projector_dims) != 2:
            raise ValueError("projector_dims must be a (hidden, output) tuple")
        proj_hidden, proj_out = projector_dims

        self.backbone = TeacherStudentWrapper(
            base_backbone,
            warm_init=True,
            base_ema_coefficient=ema_decay_start,
            final_ema_coefficient=ema_decay_end,
        )
        self.projector = TeacherStudentWrapper(
            _byol_mlp(embed_dim, proj_hidden, proj_out),
            warm_init=True,
            base_ema_coefficient=ema_decay_start,
            final_ema_coefficient=ema_decay_end,
        )
        self.predictor = _byol_mlp(proj_out, predictor_hidden_dim, proj_out)
        self.queue = UnsortedQueue(
            max_length=queue_length, shape=(proj_out,), dtype=torch.float32
        )
        self.msf_loss = MSFLoss(topk=topk)
