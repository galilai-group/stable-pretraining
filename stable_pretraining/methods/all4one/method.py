"""All4One: Symbiotic Neighbour Contrastive Learning via Self-Attention and Redundancy Reduction.

Estepa et al., ICCV 2023: https://arxiv.org/abs/2303.09417
Reference implementation: https://github.com/ImaGonEs/all4one
"""

from typing import Sequence, Union

import torch
from torch import nn

from stable_pretraining.backbone import TeacherStudentWrapper, from_timm
from stable_pretraining.callbacks import TeacherStudentCallback
from stable_pretraining.methods._base import Method, MethodOutput
from stable_pretraining.utils.all4one import (
    All4OneAttention,
    All4OneQueue,
    build_all4one_predictor,
    build_all4one_projector,
)

from .forward import all4one
from .loss import All4OneLoss
from .meta import META

__all__ = ["All4One", "All4OneOutput"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
All4OneOutput = MethodOutput


def _embed_dim(backbone: nn.Module) -> int:
    dim = getattr(backbone, "num_features", None)
    if isinstance(dim, int):
        return dim
    # Probe in eval mode so the dummy batch does not touch BatchNorm statistics.
    was_training = backbone.training
    backbone.eval()
    try:
        with torch.no_grad():
            return backbone(torch.zeros(1, 3, 224, 224)).shape[-1]
    finally:
        backbone.train(was_training)


class All4One(Method):
    """All4One with momentum teachers and neighbour attention :cite:`estepa2023all4one`.

    The paper's CIFAR recipe uses a ResNet-18 with a CIFAR stem; see
    ``benchmarks/cifar10/all4one-resnet18.py``.

    :param encoder_name: timm model name or pre-built ``nn.Module`` returning
        ``(batch, embed_dim)`` features. The embedding width is read from
        ``num_features`` when present, otherwise from a dummy forward.
    :param projector_dims: ``(hidden, ..., output)`` widths of the projector;
        the last entry is the projection/attention token width
        (default ``(2048, 2048, 256)``, as released).
    :param predictor_hidden_dim: Hidden width of each predictor (default 4096).
    :param queue_size: Number of momentum projections stored (default 98304).
    :param num_neighbours: Neighbours per query (default 5).
    :param num_heads: Attention heads per layer (default 8).
    :param num_layers: Transformer encoder depth (default 3).
    :param dropout: Transformer dropout (default 0.1).
    :param ema_decay_start: Initial parameter-only EMA coefficient (default 0.99).
    :param ema_decay_end: Final cosine-scheduled coefficient (default 1.0).
    :param temperature: Neighbour contrast temperature (default 0.2).
    :param centroid_temperature: Centroid contrast temperature (default 0.1).
    :param neighbour_weight: Weight of neighbour contrast (default 0.5).
    :param centroid_weight: Weight of centroid contrast (default 0.5).
    :param feature_diagonal_weight: Diagonal feature RMS weight (default 2.5,
        released code).
    :param feature_off_diagonal_weight: Off-diagonal feature RMS weight
        (default 2.5).
    :param low_resolution: Adapt a named timm backbone for small images.
    :param pretrained: Load pretrained timm weights.

    Note:
        Projector and loss defaults follow the released implementation; see
        the All4One guide for differences from the paper. Teacher BatchNorm
        buffers evolve through teacher forwards, independently of the
        student. Set ``model.optim`` for a dataset-specific recipe (the
        released code uses a separate attention learning rate); otherwise
        Module's default optimizer is used. Manager supplies the EMA
        callback; direct Trainer use is also supported via
        ``configure_callbacks`` without duplicating an existing callback.
        Checkpoints store weights, queue contents/pointer, and EMA
        coefficients.
    """

    forward_fn = all4one
    meta = META

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_dims: Sequence[int] = (2048, 2048, 256),
        predictor_hidden_dim: int = 4096,
        queue_size: int = 98304,
        num_neighbours: int = 5,
        num_heads: int = 8,
        num_layers: int = 3,
        dropout: float = 0.1,
        ema_decay_start: float = 0.99,
        ema_decay_end: float = 1.0,
        temperature: float = 0.2,
        centroid_temperature: float = 0.1,
        neighbour_weight: float = 0.5,
        centroid_weight: float = 0.5,
        feature_diagonal_weight: float = 2.5,
        feature_off_diagonal_weight: float = 2.5,
        low_resolution: bool = False,
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        if isinstance(encoder_name, str):
            backbone = from_timm(
                encoder_name,
                num_classes=0,
                low_resolution=low_resolution,
                pretrained=pretrained,
            )
        elif isinstance(encoder_name, nn.Module):
            backbone = encoder_name
        else:
            raise TypeError("encoder_name must be a timm model name or an nn.Module")
        if len(projector_dims) < 2:
            raise ValueError("projector_dims must be (hidden, ..., output)")
        *hidden_dims, projection_dim = projector_dims
        if projection_dim < 2:
            raise ValueError("projection_dim must be at least two for feature contrast")
        embed_dim = _embed_dim(backbone)
        self.embed_dim = embed_dim
        projector = build_all4one_projector(embed_dim, hidden_dims, projection_dim)
        ema = dict(
            base_ema_coefficient=ema_decay_start,
            final_ema_coefficient=ema_decay_end,
            update_buffers=False,
            ema_schedule="step",
        )
        self.backbone = TeacherStudentWrapper(backbone, **ema)
        self.projector = TeacherStudentWrapper(projector, **ema)
        self.predictor = build_all4one_predictor(projection_dim, predictor_hidden_dim)
        self.centroid_predictor = build_all4one_predictor(
            projection_dim, predictor_hidden_dim
        )
        self.attention = All4OneAttention(
            projection_dim, num_neighbours, num_heads, num_layers, dropout
        )
        self.queue = All4OneQueue(projection_dim, queue_size, num_neighbours)
        self.all4one_loss = All4OneLoss(
            temperature,
            centroid_temperature,
            neighbour_weight,
            centroid_weight,
            feature_diagonal_weight,
            feature_off_diagonal_weight,
        )

    def configure_callbacks(self) -> list[TeacherStudentCallback]:
        """Supply EMA updates if Manager or the caller has not already done so.

        Returns:
            One EMA callback, or an empty list if the trainer already has one.
        """
        if self._trainer is not None and any(
            isinstance(callback, TeacherStudentCallback)
            for callback in self.trainer.callbacks
        ):
            return []
        return [TeacherStudentCallback()]
