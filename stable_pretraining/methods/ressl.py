"""ReSSL: Relational Self-Supervised Learning.

Student-teacher self-supervised learning with relational distributions over
a memory queue of teacher projections. The EMA teacher embeds a weakly
augmented view; the student embeds a strongly augmented view and is trained
to match the teacher's (sharper) similarity distribution over the queue:

    p_t = softmax(z_t Q^T / tau_t),  p_s = softmax(z_s Q^T / tau_s)
    L   = H(p_t, p_s)                                  (Eqs. 3-5)

References:
    Zheng et al., "ReSSL: Relational Self-Supervised Learning with
    Weak Augmentation," NeurIPS 2021. https://arxiv.org/abs/2107.09282
"""

from dataclasses import dataclass
from typing import Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.utils import ModelOutput

from stable_pretraining import Module
from stable_pretraining.backbone import from_timm
from stable_pretraining.backbone.ressl import ReSSLTeacherStudentWrapper
from stable_pretraining.callbacks.queues import UnsortedQueue
from stable_pretraining.forward import ressl as ressl_forward
from stable_pretraining.losses import ReSSLLoss
from stable_pretraining.utils import all_gather


@dataclass
class ReSSLOutput(ModelOutput):
    """Output from ReSSL forward pass.

    :ivar loss: Relational cross-entropy (0 in eval mode)
    :ivar embedding: Student backbone features of the strong view (of
        ``view1`` in eval mode)
    :ivar projection: L2-normalized student projections (None in eval mode)
    """

    loss: torch.Tensor = None
    embedding: torch.Tensor = None
    projection: Optional[torch.Tensor] = None


def _projector(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.ReLU(inplace=True),
        nn.Linear(hidden_dim, out_dim),
    )


class ReSSL(Module):
    """ReSSL with an EMA teacher and a FIFO queue of teacher projections.

    Only parameters are EMA-updated; the teacher keeps its own BatchNorm
    statistics (:class:`~stable_pretraining.backbone.ReSSLTeacherStudentWrapper`).
    The paper's CIFAR-10 recipe is ``encoder_name="resnet18",
    low_resolution=True``, ``queue_length=4096`` and a constant EMA decay of
    0.99 (see ``benchmarks/cifar10/ressl-resnet18.py``).

    :param encoder_name: timm model name or pre-built ``nn.Module``.
    :param projector_dims: ``(hidden, output)`` for the 2-layer head
        (default ``(4096, 512)``, the paper's ImageNet head).
    :param queue_length: Number of teacher projections in the queue
        (default 4096, the best memory-buffer size in the paper's ablation,
        Table 4: 90.04% CIFAR-10 linear accuracy vs 89.37% at 256).
    :param temperature_student: Student temperature tau_s (default 0.1).
    :param temperature_teacher: Teacher temperature tau_t (default 0.05).
    :param ema_decay_start: Initial EMA decay (default 0.996, paper).
    :param ema_decay_end: Final EMA decay (default 0.996; the paper keeps
        the momentum constant).
    :param low_resolution: Adapt first conv for low-res input.
    :param pretrained: Load pretrained timm weights.

    Note:
        Use :class:`~stable_pretraining.callbacks.TeacherStudentCallback`
        (added automatically by :class:`~stable_pretraining.Manager`) to drive
        teacher EMA updates during training. ``view1`` is the weak (teacher)
        view and ``view2`` the strong (student) view.
    """

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_dims: Sequence[int] = (4096, 512),
        queue_length: int = 4096,
        temperature_student: float = 0.1,
        temperature_teacher: float = 0.05,
        ema_decay_start: float = 0.996,
        ema_decay_end: float = 0.996,
        low_resolution: bool = False,
        pretrained: bool = False,
    ):
        super().__init__()
        if queue_length <= 0:
            raise ValueError("queue_length must be positive")
        if len(projector_dims) != 2:
            raise ValueError("projector_dims must be a (hidden, output) tuple")

        if isinstance(encoder_name, str):
            base = from_timm(
                encoder_name,
                num_classes=0,
                low_resolution=low_resolution,
                pretrained=pretrained,
            )
        else:
            base = encoder_name

        # Probe in eval mode so BatchNorm statistics are not touched.
        was_training = base.training
        base.eval()
        with torch.no_grad():
            embed_dim = base(torch.zeros(1, 3, 224, 224)).shape[-1]
        base.train(was_training)
        self.embed_dim = embed_dim

        proj_hidden, proj_out = projector_dims
        self.backbone = ReSSLTeacherStudentWrapper(
            base,
            warm_init=True,
            base_ema_coefficient=ema_decay_start,
            final_ema_coefficient=ema_decay_end,
        )
        self.projector = ReSSLTeacherStudentWrapper(
            _projector(embed_dim, proj_hidden, proj_out),
            warm_init=True,
            base_ema_coefficient=ema_decay_start,
            final_ema_coefficient=ema_decay_end,
        )

        # A full queue of random unit vectors, as in the official code.
        self.queue = UnsortedQueue(
            max_length=queue_length, shape=(proj_out,), dtype=torch.float32
        )
        with torch.no_grad():
            self.queue.append(F.normalize(torch.randn(queue_length, proj_out), dim=-1))

        self.ressl_loss = ReSSLLoss(
            temperature_student=temperature_student,
            temperature_teacher=temperature_teacher,
        )

    def forward(
        self,
        view1: Union[torch.Tensor, dict],
        view2: Optional[Union[torch.Tensor, str]] = None,
        stage: Optional[str] = None,
    ) -> Union[ReSSLOutput, dict]:
        """Run ReSSL on a weak/strong view pair, or on a batch dict.

        Called as ``model(batch, stage="fit")`` or ``model(batch, "fit")``, the
        way :class:`~stable_pretraining.Module` steps and
        :class:`~stable_pretraining.callbacks.OnlineProbe` call it, it runs
        :func:`~stable_pretraining.forward.ressl` on the batch dict and returns
        its output dict. Called on image tensors, it returns a
        ``ReSSLOutput``; with ``view2=None`` it only embeds ``view1`` with the
        student backbone.
        """
        if isinstance(view1, dict):
            if stage is None and isinstance(view2, str):
                stage = view2
            if stage is None:
                raise ValueError(
                    "A batch dict needs a stage, e.g. model(batch, stage='fit')."
                )
            return ressl_forward(self, view1, stage)

        if view2 is None:
            with torch.no_grad():
                embedding = self.backbone.forward_student(view1)
            return ReSSLOutput(
                loss=torch.zeros((), device=embedding.device, dtype=embedding.dtype),
                embedding=embedding.detach(),
            )

        # Student on the strong view
        features = self.backbone.forward_student(view2)
        z_s = F.normalize(self.projector.forward_student(features), dim=-1)

        # Teacher on the weak view; shuffled so SplitBatchNorm groups are random
        with torch.no_grad():
            shuffle = torch.randperm(view1.shape[0], device=view1.device)
            z_t = self.projector.forward_teacher(
                self.backbone.forward_teacher(view1[shuffle])
            )
            z_t = F.normalize(z_t, dim=-1)[torch.argsort(shuffle)]

        loss = self.ressl_loss(z_s, z_t, self.queue.get().detach().clone())

        if self.training:
            with torch.no_grad():
                self.queue.append(torch.cat(all_gather(z_t), dim=0))

        return ReSSLOutput(loss=loss, embedding=features.detach(), projection=z_s)
