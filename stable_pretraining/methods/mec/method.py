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

from typing import Sequence, Union

import torch
import torch.nn as nn

from stable_pretraining.backbone import TeacherStudentWrapper, from_timm
from stable_pretraining.methods._base import Method, MethodOutput

from .forward import mec
from .loss import MECLoss
from .meta import META

__all__ = ["MEC", "MECOutput"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
MECOutput = MethodOutput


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


class MEC(Method):
    """MEC self-supervised learning with EMA target network :cite:`liu2022self`.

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

    forward_fn = mec
    meta = META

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
