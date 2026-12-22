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

from dataclasses import dataclass
from typing import Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.utils import ModelOutput

from stable_pretraining import Module
from stable_pretraining.backbone import TeacherStudentWrapper, from_timm
from stable_pretraining.callbacks.queues import UnsortedQueue
from stable_pretraining.forward import _msf_enqueue
from stable_pretraining.forward import msf as msf_forward
from stable_pretraining.losses import MSFLoss
from stable_pretraining.methods.byol import _byol_mlp


@dataclass
class MSFOutput(ModelOutput):
    """Output from MSF forward pass.

    :ivar loss: Asymmetric MSF loss (0 when ``view2`` is ``None``)
    :ivar embedding: Teacher backbone features, ``[B, D]`` for one view and
        ``[2B, D]`` for two views (always detached)
    :ivar projection: Student projection of the query view ``[B, P]``
        (``None`` when ``view2`` is ``None``)
    """

    loss: torch.Tensor = None
    embedding: torch.Tensor = None
    projection: Optional[torch.Tensor] = None


class MSF(Module):
    """MSF: BYOL with a k-nearest-neighbour target from a memory bank.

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

    def forward(
        self,
        view1: Union[torch.Tensor, dict],
        view2: Optional[torch.Tensor] = None,
        stage: Optional[str] = None,
    ) -> Union[MSFOutput, dict]:
        """Run MSF on two views, or on a batch dict with a stage.

        Called as ``model(batch, stage="fit")``, the way
        :class:`~stable_pretraining.Module` training and validation steps call
        it, it runs :func:`~stable_pretraining.forward.msf` on the batch dict
        and returns its output dict, so the class trains with
        :class:`~stable_pretraining.Manager`. Called on image tensors, it
        returns an :class:`MSFOutput`; with ``view2=None`` it only embeds
        ``view1`` with the teacher backbone. In training mode the target is
        enqueued in the memory bank; in eval mode the loss is computed against
        the current bank plus the target, and the bank is left unchanged.
        """
        if isinstance(view1, dict):
            # Module steps call ``model(batch, stage=...)``; callbacks such as
            # OnlineProbe call ``forward(batch, stage)`` positionally.
            if stage is None and isinstance(view2, str):
                stage = view2
            if stage is None:
                raise ValueError(
                    "A batch dict needs a stage, e.g. model(batch, stage='fit')."
                )
            return msf_forward(self, view1, stage)

        if view2 is None:
            with torch.no_grad():
                embedding = self.backbone.forward_teacher(view1)
            return MSFOutput(
                loss=torch.zeros((), device=embedding.device, dtype=embedding.dtype),
                embedding=embedding.detach(),
                projection=None,
            )

        # Target path: EMA teacher on both views, normalized target projection
        with torch.no_grad():
            t1 = self.backbone.forward_teacher(view1)
            t2 = self.backbone.forward_teacher(view2)
            target = F.normalize(self.projector.forward_teacher(t2), dim=-1).float()
            if self.training:
                bank = _msf_enqueue(self.queue, target)
            else:
                bank = torch.cat([self.queue.get().to(target), target], dim=0)

        # Online path: the query view only
        projection = self.projector.forward_student(
            self.backbone.forward_student(view1)
        )
        loss = self.msf_loss(self.predictor(projection), target, bank)

        return MSFOutput(
            loss=loss,
            embedding=torch.cat([t1, t2], dim=0).detach(),
            projection=projection,
        )
