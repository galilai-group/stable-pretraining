"""ReSA: Representation Self-Assignment.

Contrastive learning whose targets come from the encoder's own similarity
structure. Sinkhorn-Knopp turns the cosine similarities between the student's
and the EMA teacher's encoder features of the first (weakly augmented) view
into soft labels, and each student projection learns to match them against the
teacher projection of the other view.

References:
    Weng et al. "Clustering Properties of Self-Supervised Learning." ICML 2025.
    https://arxiv.org/abs/2501.18452

Example::

    import lightning as pl
    import stable_pretraining as spt

    model = spt.ReSA(encoder_name="resnet18", low_resolution=True)

    trainer = pl.Trainer(max_epochs=1000)
    spt.Manager(trainer=trainer, module=model, data=data)()
"""

from typing import Sequence, Union

import torch
import torch.nn as nn

from stable_pretraining.backbone import TeacherStudentWrapper, from_timm
from stable_pretraining.methods._base import Method, MethodOutput

from .forward import resa
from .loss import ReSALoss
from .meta import META

__all__ = ["ReSA", "ReSAOutput"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
ReSAOutput = MethodOutput


def _build_resa_projector(in_dim: int, dims: Sequence[int]) -> nn.Module:
    """ReSA projector: Linear -> BN -> ReLU -> ... -> Linear -> BN(affine=False).

    :param in_dim: Backbone output dimension
    :param dims: Hidden + output dimensions, e.g. (2048, 2048, 512)
    """
    if len(dims) < 1:
        raise ValueError(
            "projector_dims must contain at least one entry (the output dim)"
        )
    layers = []
    prev = in_dim
    for i, dim in enumerate(dims):
        layers.append(nn.Linear(prev, dim))
        if i == len(dims) - 1:
            layers.append(nn.BatchNorm1d(dim, affine=False))
        else:
            layers.append(nn.BatchNorm1d(dim))
            layers.append(nn.ReLU(inplace=True))
        prev = dim
    return nn.Sequential(*layers)


class ReSA(Method):
    """ReSA self-supervised learning with an EMA teacher and Sinkhorn soft labels :cite:`weng2025clustering`.

    The official CIFAR recipe uses ``encoder_name="resnet18",
    low_resolution=True`` with the default ``projector_dims``.

    Architecture:
        - **Backbone**: any feature extractor producing a flat [B, D] embedding,
          wrapped with an EMA teacher
        - **Projector**: MLP ending in a BatchNorm without affine parameters,
          also wrapped with an EMA teacher
        - **Loss**: :class:`~stable_pretraining.losses.ReSALoss`

    :param encoder_name: timm model name (e.g. ``"resnet18"``,
        ``"vit_small_patch16_224"``) or a pre-instantiated ``nn.Module`` whose
        ``forward`` returns a ``[B, D]`` tensor.
    :param projector_dims: Hidden + output dimensions of the projector.
        ``(2048, 2048, 512)`` matches the official CIFAR recipe.
    :param temperature: Temperature of the cross-view predictions (0.4 in the
        paper).
    :param sinkhorn_temperature: Temperature of the similarities that build the
        soft labels (0.05 in the paper).
    :param sinkhorn_iterations: Sinkhorn-Knopp normalization rounds (3 in the
        paper).
    :param ema_decay_start: Initial teacher EMA decay (0.996 in the paper).
    :param ema_decay_end: Final teacher EMA decay (1.0).
    :param low_resolution: Adapt the first conv for 32x32 inputs (CIFAR-style).
    :param pretrained: Load pretrained timm weights for the encoder.

    Note:
        Put the weakly augmented view (crop and flip only) first in
        ``batch["views"]``: the soft labels are built from it. Use
        :class:`~stable_pretraining.callbacks.TeacherStudentCallback` to drive
        the teacher EMA updates during training. It updates the teacher every
        step but recomputes the momentum once per epoch, so the momentum lags
        the official code's per-iteration schedule by at most one epoch.

    Example::

        model = ReSA(encoder_name="resnet18", low_resolution=True)

        weak = torch.randn(256, 3, 32, 32)
        strong = torch.randn(256, 3, 32, 32)
        out = model(weak, strong)  # train mode: runs forward.resa with stage "fit"
        out.loss.backward()

        # eval: single view, teacher embedding only (out.loss is None)
        model.eval()
        out = model(weak)
        features = out.embedding  # [256, embed_dim], from the teacher
    """

    forward_fn = resa
    meta = META

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_dims: Sequence[int] = (2048, 2048, 512),
        temperature: float = 0.4,
        sinkhorn_temperature: float = 0.05,
        sinkhorn_iterations: int = 3,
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

        self.backbone = TeacherStudentWrapper(
            base_backbone,
            warm_init=True,
            base_ema_coefficient=ema_decay_start,
            final_ema_coefficient=ema_decay_end,
        )
        self.projector = TeacherStudentWrapper(
            _build_resa_projector(embed_dim, list(projector_dims)),
            warm_init=True,
            base_ema_coefficient=ema_decay_start,
            final_ema_coefficient=ema_decay_end,
        )
        self.resa_loss = ReSALoss(
            temperature=temperature,
            sinkhorn_temperature=sinkhorn_temperature,
            sinkhorn_iterations=sinkhorn_iterations,
        )
