"""I-JEPA: Image-based Joint-Embedding Predictive Architecture.

Self-supervised learning via predicting target patch representations
from context patch representations using a lightweight predictor.

References:
    Assran et al. "Self-Supervised Learning from Images with a
    Joint-Embedding Predictive Architecture." CVPR 2023.
    https://arxiv.org/abs/2301.08243

Example::

    from stable_pretraining.methods import IJEPA
    from stable_pretraining.callbacks import TeacherStudentCallback
    import lightning as pl

    # Create model
    model = IJEPA(
        model_or_model_name="vit_base_patch16_224",
        predictor_embed_dim=384,
        predictor_depth=6,
        num_targets=4,
    )

    # Training with PyTorch Lightning
    trainer = pl.Trainer(
        max_epochs=300,
        callbacks=[TeacherStudentCallback()],  # Handles EMA updates
    )
    trainer.fit(model, dataloader)

    # Get encoder for downstream tasks
    encoder = model.encoder.student
"""

import math
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn

from stable_pretraining.backbone import (
    FlexibleTransformer,
    IJEPAMasking,
    MaskedEncoder,
    TeacherStudentWrapper,
)
from stable_pretraining.methods._base import Method, MethodOutput

from .forward import ijepa
from .meta import META

__all__ = ["IJEPA", "IJEPAOutput"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
IJEPAOutput = MethodOutput


def _images(
    images: torch.Tensor,
    embedding_source: Optional[str] = None,
    label: Optional[torch.Tensor] = None,
) -> dict:
    """Pack ``model(images, embedding_source=...)`` into the batch dict of :func:`ijepa`."""
    batch = {"image": images}
    if embedding_source is not None:
        batch["embedding_source"] = embedding_source
    if label is not None:
        batch["label"] = label
    return batch


class IJEPA(Method):
    """I-JEPA: Image-based Joint-Embedding Predictive Architecture :cite:`assran2023self`.

    Architecture:
        - **Context Encoder** (student): Encodes visible/context patches
        - **Target Encoder** (teacher): EMA copy, encodes target patches
        - **Predictor**: Lightweight transformer predicting targets from context

    The context encoder is wrapped with :class:`TeacherStudentWrapper`, enabling
    automatic EMA updates via :class:`TeacherStudentCallback`.

    :param model_or_model_name: timm model name string or pre-instantiated nn.Module
    :param predictor_embed_dim: Predictor hidden dimension (default: 384)
    :param predictor_depth: Number of predictor blocks (default: 6)
    :param num_targets: Number of target blocks to sample (default: 4)
    :param target_scale: (min, max) fraction of patches per target block
    :param target_aspect_ratio: (min, max) aspect ratio of target blocks
    :param context_scale: (min, max) fraction of non-target patches as context
    :param ema_decay_start: Initial EMA decay (default: 0.996)
    :param ema_decay_end: Final EMA decay (default: 1.0)
    :param pretrained: Load pretrained encoder weights. They are kept as loaded,
        without the depth rescaling of I-JEPA's random init. With a module nothing is
        loaded; set ``True`` if its weights are already trained, to keep them too.

    Example::

        # Basic usage
        model = IJEPA("vit_base_patch16_224")
        images = torch.randn(4, 3, 224, 224)

        # Training mode: predicts masked targets
        model.train()
        output = model(images)
        output.loss.backward()

        # Eval mode: encodes all patches (no masking); out.loss is None
        model.eval()
        output = model(images)
        features = output.embedding  # [B, D], mean of output.patch_embedding

        # Training with spt.Manager calls model(batch, stage="fit") on
        # {"image": ...} batches; set model.embedding_source = "student" to
        # probe the student instead of the teacher during training.

    Note:
        - Use :class:`TeacherStudentCallback` to handle EMA updates automatically
        - Access trained encoder via ``model.encoder.student``
    """

    forward_fn = ijepa
    meta = META
    inputs = _images

    def __init__(
        self,
        model_or_model_name: Union[str, nn.Module] = "vit_base_patch16_224",
        predictor_embed_dim: int = 384,
        predictor_depth: int = 6,
        num_targets: int = 4,
        target_scale: Tuple[float, float] = (0.15, 0.2),
        target_aspect_ratio: Tuple[float, float] = (0.75, 1.5),
        context_scale: Tuple[float, float] = (0.85, 1.0),
        ema_decay_start: float = 0.996,
        ema_decay_end: float = 1.0,
        pretrained: bool = False,
    ):
        super().__init__()

        # Encoder with EMA wrapper (enables TeacherStudentCallback)
        base_encoder = MaskedEncoder(
            model_or_model_name,
            masking=None,
            pretrained=pretrained,
        )
        self.encoder = TeacherStudentWrapper(
            base_encoder,
            warm_init=True,
            base_ema_coefficient=ema_decay_start,
            final_ema_coefficient=ema_decay_end,
        )

        embed_dim = base_encoder.embed_dim
        num_patches = base_encoder.default_grid_h * base_encoder.default_grid_w

        # Lightweight predictor: cross-attention from target queries to context
        self.predictor = FlexibleTransformer(
            input_dim=embed_dim,
            hidden_dim=predictor_embed_dim,
            output_dim=embed_dim,
            num_patches=num_patches,
            depth=predictor_depth,
            num_heads=max(1, predictor_embed_dim // 64),
            self_attn=True,
            cross_attn=False,
            add_mask_token=True,
            use_adaln=False,
            num_prefix_tokens=0,
            zero_init_output=False,
        )

        # I-JEPA multi-block masking
        self.masking = IJEPAMasking(
            num_targets=num_targets,
            target_scale=target_scale,
            target_aspect_ratio=target_aspect_ratio,
            context_scale=context_scale,
        )

        self.embed_dim = embed_dim
        self._fix_init_weight(pretrained)

    def _fix_init_weight(self, pretrained: bool):
        """Rescale attention proj and MLP output weights by depth, matching I-JEPA init from the repo."""

        def rescale(param, layer_id):
            param.div_(math.sqrt(2.0 * layer_id))

        # part of the random init, so it must not touch a pretrained encoder
        if not pretrained:
            for encoder in (self.encoder.student, self.encoder.teacher):
                for layer_id, block in enumerate(encoder.vit.blocks):
                    rescale(block.attn.proj.weight.data, layer_id + 1)
                    rescale(block.mlp.fc2.weight.data, layer_id + 1)

        for layer_id, block in enumerate(self.predictor.blocks):
            rescale(block.attn.proj.weight.data, layer_id + 1)
            rescale(block.mlp.fc2.weight.data, layer_id + 1)
