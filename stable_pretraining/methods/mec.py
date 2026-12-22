"""MEC: Maximum Entropy Coding.

Self-supervised learning that maximizes the entropy of the representation,
estimated by the coding length of a lossy compression of the batch. The
architecture follows BYOL: the student has a backbone, projector, and
predictor; the teacher (EMA of student) has only a backbone and projector.
The loss is a Taylor-series estimate of ``log det(I + λ C)`` over the
cross-view correlation between student predictions and teacher projections.

References:
    Liu et al. "Self-Supervised Learning via Maximum Entropy Coding."
    NeurIPS 2022. https://arxiv.org/abs/2210.11464
"""

from dataclasses import dataclass
from typing import Optional, Sequence, Union

import torch
import torch.nn as nn
from transformers.utils import ModelOutput

from stable_pretraining import Module
from stable_pretraining.backbone import TeacherStudentWrapper, from_timm
from stable_pretraining.forward import _mec_lambda_inv_scale
from stable_pretraining.forward import mec as mec_forward
from stable_pretraining.losses import MECLoss
from stable_pretraining.utils import get_world_size


@dataclass
class MECOutput(ModelOutput):
    """Output from MEC forward pass.

    :ivar loss: Symmetric MEC loss (0 in eval mode)
    :ivar embedding: Teacher backbone features (always detached)
    :ivar prediction: Student predictor output [2B, P] (None in eval)
    :ivar target: Teacher projector output [2B, P] (None in eval, detached)
    :ivar entropy: Coding-length entropy estimate, detached (None in eval)
    """

    loss: torch.Tensor = None
    embedding: torch.Tensor = None
    prediction: Optional[torch.Tensor] = None
    target: Optional[torch.Tensor] = None
    entropy: Optional[torch.Tensor] = None


def _mec_projector(in_dim: int, dims: Sequence[int]) -> nn.Module:
    """MEC projector: 3-layer MLP with BN, no final ReLU (as in SimSiam)."""
    hidden1, hidden2, out_dim = dims
    return nn.Sequential(
        nn.Linear(in_dim, hidden1, bias=False),
        nn.BatchNorm1d(hidden1),
        nn.ReLU(inplace=True),
        nn.Linear(hidden1, hidden2, bias=False),
        nn.BatchNorm1d(hidden2),
        nn.ReLU(inplace=True),
        nn.Linear(hidden2, out_dim, bias=False),
        nn.BatchNorm1d(out_dim, affine=False),
    )


def _mec_predictor(dim: int, hidden_dim: int) -> nn.Module:
    """MEC predictor: 2-layer MLP with bottleneck."""
    return nn.Sequential(
        nn.Linear(dim, hidden_dim, bias=False),
        nn.BatchNorm1d(hidden_dim),
        nn.ReLU(inplace=True),
        nn.Linear(hidden_dim, dim),
    )


class MEC(Module):
    """MEC self-supervised learning with EMA target network.

    :param encoder_name: timm model name or pre-built ``nn.Module``.
    :param projector_dims: Output sizes of the 3 projector layers
        ``(hidden, hidden, output)`` (default ``(2048, 2048, 2048)``; the
        official code uses the backbone width for the two hidden layers).
    :param predictor_hidden_dim: Predictor bottleneck dim (default 512).
    :param eps: Coding distortion ``ε``; ``1/λ = m ε / d`` (default 64).
    :param taylor_order: Taylor expansion terms for ``log det`` (default 4).
    :param symmetric: Symmetrize the cross-correlation ``C`` so the Taylor
        series stays bounded; see :class:`~stable_pretraining.losses.MECLoss`.
        Recommended for small-scale training (default False, as in the paper).
    :param warmup_epochs: Epochs over which ``1/λ`` decays linearly from
        ``warmup_lambda_scale / λ`` to ``1/λ`` (default 10).
    :param warmup_lambda_scale: Starting multiplier on ``1/λ`` (default 8).
    :param ema_decay_start: Initial EMA decay (default 0.996).
    :param ema_decay_end: Final EMA decay (default 1.0).
    :param low_resolution: Adapt first conv for low-res input.
    :param pretrained: Load pretrained timm weights.

    Note:
        Use :class:`~stable_pretraining.callbacks.TeacherStudentCallback`
        to drive teacher EMA updates during training. The ``1/λ`` warm-up
        keeps the Taylor expansion convergent early in training; it steps
        once per epoch, whereas the reference implementation steps per
        iteration. No optimizer is set here: the paper uses SGD (lr
        ``0.5 · batch / 256``, momentum 0.9, weight decay 1e-5) with a
        cosine schedule; set it with ``model.optim = {...}``.

    Example:
        ::

            model = MEC("resnet18", low_resolution=True, symmetric=True)
            model.optim = {"optimizer": {"type": "SGD", "lr": 0.5, "momentum": 0.9}}
            spt.Manager(trainer=trainer, module=model, data=data)()
    """

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_dims: Sequence[int] = (2048, 2048, 2048),
        predictor_hidden_dim: int = 512,
        eps: float = 64.0,
        taylor_order: int = 4,
        symmetric: bool = False,
        warmup_epochs: int = 10,
        warmup_lambda_scale: float = 8.0,
        ema_decay_start: float = 0.996,
        ema_decay_end: float = 1.0,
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

        if len(projector_dims) != 3:
            raise ValueError(
                "projector_dims must be a (hidden, hidden, output) tuple, "
                f"got {tuple(projector_dims)}"
            )

        self.backbone = TeacherStudentWrapper(
            base_backbone,
            warm_init=True,
            base_ema_coefficient=ema_decay_start,
            final_ema_coefficient=ema_decay_end,
        )
        self.projector = TeacherStudentWrapper(
            _mec_projector(embed_dim, projector_dims),
            warm_init=True,
            base_ema_coefficient=ema_decay_start,
            final_ema_coefficient=ema_decay_end,
        )
        self.predictor = _mec_predictor(projector_dims[-1], predictor_hidden_dim)
        self.mec_loss = MECLoss(eps=eps, order=taylor_order, symmetric=symmetric)
        # Attribute names read by ``stable_pretraining.forward.mec``.
        self.mec_warmup_epochs = warmup_epochs
        self.mec_warmup_lambda_scale = warmup_lambda_scale

    def forward(
        self,
        view1: Union[torch.Tensor, dict],
        view2: Optional[Union[torch.Tensor, str]] = None,
        stage: Optional[str] = None,
    ) -> Union[MECOutput, dict]:
        """Run MEC on two views, or on a batch dict with a stage.

        Called as ``model(batch, stage="fit")`` or ``model(batch, "fit")`` (the
        way :class:`~stable_pretraining.Module` and
        :class:`~stable_pretraining.callbacks.OnlineProbe` call it), it runs
        :func:`~stable_pretraining.forward.mec` on the batch dict and returns
        its output dict, so the class trains with
        :class:`~stable_pretraining.Manager`. Called on image tensors, it
        returns a :class:`MECOutput`; with ``view2=None`` it only embeds
        ``view1`` with the teacher backbone and the loss is zero.
        """
        if isinstance(view1, dict):
            if stage is None and isinstance(view2, str):
                stage = view2
            if stage is None:
                raise ValueError(
                    "A batch dict needs a stage, e.g. model(batch, stage='fit')."
                )
            return mec_forward(self, view1, stage)

        if view2 is None:
            with torch.no_grad():
                embedding = self.backbone.forward_teacher(view1)
            return MECOutput(
                loss=torch.zeros((), device=embedding.device, dtype=embedding.dtype),
                embedding=embedding.detach(),
            )

        # Student path: backbone -> projector -> predictor
        p1 = self.predictor(
            self.projector.forward_student(self.backbone.forward_student(view1))
        )
        p2 = self.predictor(
            self.projector.forward_student(self.backbone.forward_student(view2))
        )

        # Teacher path: detached, EMA target
        with torch.no_grad():
            t1 = self.backbone.forward_teacher(view1)
            t2 = self.backbone.forward_teacher(view2)
            zt1 = self.projector.forward_teacher(t1)
            zt2 = self.projector.forward_teacher(t2)

        lambda_inv_scale = _mec_lambda_inv_scale(self)
        loss = (
            self.mec_loss(p1, zt2, lambda_inv_scale)
            + self.mec_loss(p2, zt1, lambda_inv_scale)
        ) / 2

        # Coding length mu * tr(log(I + lambda C)) / m, as in ``forward.mec``.
        batch_size = p1.size(0) * get_world_size()
        dim = p1.size(1)
        lambda_inv = self.mec_loss.lambda_inv(batch_size, dim) * lambda_inv_scale
        entropy = -loss.detach() * (batch_size + dim) / 2 / lambda_inv

        return MECOutput(
            loss=loss,
            embedding=torch.cat([t1, t2], dim=0).detach(),
            prediction=torch.cat([p1, p2], dim=0),
            target=torch.cat([zt1, zt2], dim=0).detach(),
            entropy=entropy,
        )
