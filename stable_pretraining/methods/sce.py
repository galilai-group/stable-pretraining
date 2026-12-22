"""SCE: Similarity Contrastive Estimation.

Soft contrastive learning with a momentum teacher and a FIFO queue of teacher
keys (MoCo-style). The student query ``q`` of one view is trained to predict a
target distribution over ``[positive key, queue]`` that mixes the one-hot
positive with the teacher's relational similarities to the queue:

    s_ik = 1[i!=k] exp(k_i . z_k / tau_m) / sum_j 1[i!=j] exp(k_i . z_j / tau_m)  (Eq. 3)
    w_ik = lambda 1[i=k] + (1 - lambda) s_ik                                       (Eq. 6)
    L    = -1/N sum_i sum_k w_ik log softmax_k(q_i . z_k / tau)                   (Eq. 8)

References:
    Denize et al. "Similarity Contrastive Estimation for Self-Supervised Soft
    Contrastive Learning." WACV 2023. https://arxiv.org/abs/2111.14585
"""

from dataclasses import dataclass
from typing import Optional, Sequence, Union

import torch
import torch.nn as nn
from transformers.utils import ModelOutput

from stable_pretraining import Module
from stable_pretraining.backbone import TeacherStudentWrapper, from_timm
from stable_pretraining.callbacks.queues import UnsortedQueue
from stable_pretraining.forward import _sce_step
from stable_pretraining.forward import sce as sce_forward
from stable_pretraining.losses import SCELoss
from stable_pretraining.methods.mocov2 import _projector


@dataclass
class SCEOutput(ModelOutput):
    """Structured output of the :class:`SCE` SSL method.

    :ivar loss: SCE loss (0 when only ``view1`` is given)
    :ivar embedding: Teacher backbone features of ``view1`` [B, D]
    :ivar projection: L2-normalised student projection (query) of ``view1``
        [B, P] (None when only ``view1`` is given)
    """

    loss: torch.Tensor = None
    embedding: torch.Tensor = None
    projection: Optional[torch.Tensor] = None


class SCE(Module):
    """SCE: soft contrastive learning against a queue of teacher keys.

    The student encodes ``view1`` (query), the EMA teacher encodes ``view2``
    (key). The loss is computed against the keys queued by previous steps;
    the current keys are enqueued afterwards (training mode only). Under DDP
    the keys of all ranks are gathered before being enqueued, so every rank
    holds the same global queue (equal per-rank batch sizes are required).

    :param encoder_name: timm model name or pre-built ``nn.Module``.
    :param projector_dims: ``(hidden, output)`` for the 2-layer head
        (default ``(2048, 128)``).
    :param queue_length: FIFO key queue size (default 65536, paper).
    :param temperature: Student temperature ``tau`` (default 0.1, paper).
    :param target_temperature: Teacher (relational) temperature ``tau_m``
        (default 0.07, paper).
    :param lambda_weight: Weight ``lambda`` of the one-hot positive in the
        target distribution (default 0.5, paper).
    :param ema_decay_start: Initial teacher momentum (default 0.996, paper).
    :param ema_decay_end: Final teacher momentum (default 1.0, paper).
    :param low_resolution: Adapt first conv for low-res input.
    :param pretrained: Load pretrained timm weights.

    Note:
        Use :class:`~stable_pretraining.callbacks.TeacherStudentCallback`
        to drive teacher EMA updates during training. The queue starts empty,
        so the loss of the very first training step is zero.

    Example:
        ::

            model = SCE("resnet18", low_resolution=True, queue_length=4096)
            model.optim = {"optimizer": {"type": "SGD", "lr": 0.03, "momentum": 0.9}}
            spt.Manager(trainer=trainer, module=model, data=data)()
    """

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_dims: Sequence[int] = (2048, 128),
        queue_length: int = 65536,
        temperature: float = 0.1,
        target_temperature: float = 0.07,
        lambda_weight: float = 0.5,
        ema_decay_start: float = 0.996,
        ema_decay_end: float = 1.0,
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

        if len(projector_dims) != 2:
            raise ValueError("projector_dims must be a (hidden, output) tuple")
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
        self.queue = UnsortedQueue(
            max_length=queue_length, shape=(proj_out,), dtype=torch.float32
        )
        self.sce_loss = SCELoss(
            temperature=temperature,
            target_temperature=target_temperature,
            lambda_weight=lambda_weight,
        )

    def forward(
        self,
        view1: Union[torch.Tensor, dict],
        view2: Optional[Union[torch.Tensor, str]] = None,
        stage: Optional[str] = None,
    ) -> Union[SCEOutput, dict]:
        """Run SCE on two views, or on a batch dict with a stage.

        Called as ``model(batch, stage="fit")`` or ``model(batch, "fit")``, the way
        :class:`~stable_pretraining.Module` training and validation steps call
        it, it runs :func:`~stable_pretraining.forward.sce` on the batch dict
        and returns its output dict, so the class trains with
        :class:`~stable_pretraining.Manager`. Called on image tensors, it
        returns an ``SCEOutput``; with ``view2=None`` it only embeds ``view1``
        with the teacher backbone. The queue is only updated in training mode.
        """
        if isinstance(view1, dict):
            # OnlineProbe calls ``fn(batch, stage)`` positionally.
            if stage is None and isinstance(view2, str):
                stage = view2
            if stage is None:
                raise ValueError(
                    "A batch dict needs a stage, e.g. model(batch, stage='fit')."
                )
            return sce_forward(self, view1, stage)

        with torch.no_grad():
            embedding = self.backbone.forward_teacher(view1).detach()

        if view2 is None:
            return SCEOutput(
                loss=torch.zeros((), device=embedding.device, dtype=embedding.dtype),
                embedding=embedding,
                projection=None,
            )

        loss, q, _ = _sce_step(self, view1, view2, update_queue=self.training)
        return SCEOutput(loss=loss, embedding=embedding, projection=q)
