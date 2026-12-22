"""All4One: Symbiotic Neighbour Contrastive Learning via Self-Attention and Redundancy Reduction.

Estepa et al., ICCV 2023: https://arxiv.org/abs/2303.09417
Reference implementation: https://github.com/ImaGonEs/all4one
"""

from dataclasses import dataclass
from typing import Any, Optional, Sequence, Union

import torch
from torch import nn
from transformers.utils import ModelOutput

from stable_pretraining import Module
from stable_pretraining.backbone import TeacherStudentWrapper, from_timm
from stable_pretraining.callbacks import TeacherStudentCallback
from stable_pretraining.forward import _all4one_train_step
from stable_pretraining.forward import all4one as all4one_forward
from stable_pretraining.losses import All4OneLoss
from stable_pretraining.utils.all4one import (
    All4OneAttention,
    All4OneQueue,
    build_all4one_predictor,
    build_all4one_projector,
)


@dataclass
class All4OneOutput(ModelOutput):
    """Output of the :class:`All4One` forward pass.

    :ivar loss: Total All4One objective (0 when ``view2`` is ``None``).
    :ivar embedding: Detached student backbone features, ``[B, D]`` for one
        view or ``[2B, D]`` for two views.
    :ivar projection: Student projections ``[2B, P]`` (``None`` for one view).
    :ivar neighbour_loss: Unweighted neighbour contrast.
    :ivar centroid_loss: Unweighted centroid contrast.
    :ivar feature_loss: Weighted feature contrast.
    """

    loss: torch.Tensor = None
    embedding: torch.Tensor = None
    projection: Optional[torch.Tensor] = None
    neighbour_loss: Optional[torch.Tensor] = None
    centroid_loss: Optional[torch.Tensor] = None
    feature_loss: Optional[torch.Tensor] = None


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


class All4One(Module):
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

    def forward(
        self,
        view1: Union[torch.Tensor, dict[str, Any]],
        view2: Optional[torch.Tensor] = None,
        stage: Optional[str] = None,
    ) -> Union[All4OneOutput, dict[str, torch.Tensor]]:
        """Run All4One on two views, or on a batch dict with a stage.

        Called as ``model(batch, stage="fit")``, the way
        :class:`~stable_pretraining.Module` steps call it, it runs
        :func:`~stable_pretraining.forward.all4one` on the batch dict and
        returns its output dict, so the class trains with
        :class:`~stable_pretraining.Manager`. Called on image tensors, it
        returns an :class:`All4OneOutput`; with ``view2=None`` it only embeds
        ``view1`` with the student backbone. The queue is updated only in
        training mode.

        Args:
            view1: First view ``[B, ...]`` or a batch dict.
            view2: Second view ``[B, ...]``; ``None`` for embedding only.
            stage: Module stage; required with a batch dict. It may also be
                passed positionally, ``model(batch, "fit")``, as callbacks
                that wrap ``forward`` (e.g. ``OnlineProbe``) call it.

        Returns:
            :class:`All4OneOutput`, or the forward function's dict for a batch dict.
        """
        if isinstance(view1, dict):
            if stage is None and isinstance(view2, str):
                # Positional stage, as wrapping callbacks (OnlineProbe) call it.
                stage = view2
            if stage is None:
                raise ValueError(
                    "A batch dict needs a stage, e.g. model(batch, stage='fit')."
                )
            return all4one_forward(self, view1, stage)

        if view2 is None:
            embedding = self.backbone.forward_student(view1).detach()
            return All4OneOutput(
                loss=torch.zeros((), device=embedding.device, dtype=embedding.dtype),
                embedding=embedding,
            )

        out = _all4one_train_step(self, view1, view2, enqueue=self.training)
        return All4OneOutput(
            loss=out["loss"],
            embedding=out["embedding"],
            projection=out["projection"],
            neighbour_loss=out["neighbour_loss"],
            centroid_loss=out["centroid_loss"],
            feature_loss=out["feature_loss"],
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
