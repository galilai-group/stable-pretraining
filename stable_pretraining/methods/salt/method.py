"""SALT: Static-teacher Asymmetric Latent Training.

SALT combines ideas from V-JEPA masking with MAE pixel reconstruction
(Stage 1) and latent target prediction with a frozen teacher (Stage 2).

References:
    Li, Xianhang, et al. "Rethinking JEPA: Compute-Efficient Video SSL
    with Frozen Teachers." 2025.
    https://arxiv.org/pdf/2509.24317

Example:
    from stable_pretraining.methods import SALT, MAE
    from stable_pretraining.backbone import MultiBlockMasking

    # Stage 1: MAE with multi-block masking
    stage1 = MAE("vit_tiny_patch16_224", masking=MultiBlockMasking())

    # Stage 2: SALT from Stage 1 checkpoint
    stage2 = SALT.from_checkpoint(
        "stage1.ckpt",
        encoder_name="vit_tiny_patch16_224",
        predictor_embed_dim=384,
        predictor_depth=12,
    )

"""

from typing import Tuple

import torch

from stable_pretraining.backbone import (
    EvalOnly,
    FlexibleTransformer,
    MaskedEncoder,
)
from stable_pretraining.methods._base import Method, MethodOutput, images

from .forward import salt
from .meta import META

__all__ = ["SALT", "SALTOutput"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
SALTOutput = MethodOutput


class SALT(Method):
    """SALT Stage 2: Static-teacher Asymmetric Latent Training :cite:`li2025rethinking`.

    Architecture:
        - **Teacher** (frozen): Encodes full unmasked image via EvalOnly(MaskedEncoder)
        - **Student** (trainable): Encodes only context (visible) patches
        - **Predictor**: Lightweight transformer predicting teacher latents at target positions

    :param encoder_name: timm model name (e.g., "vit_tiny_patch16_224")
    :param predictor_embed_dim: Predictor hidden dimension (default: 384)
    :param predictor_depth: Number of predictor blocks (default: 12)
    :param predictor_num_heads: Number of predictor attention heads (default: 16)
    :param num_targets: Number of target blocks for masking (default: 4)
    :param context_scale: (min, max) scale for context block
    :param target_scale: (min, max) scale for each target block
    :param context_aspect_ratio: (min, max) aspect ratio for context block
    :param target_aspect_ratio: (min, max) aspect ratio for target blocks
    :param teacher_state_dict: Optional state dict to load into teacher encoder
    :param pretrained: Load pretrained encoder weights

    Example::

        model = SALT("vit_tiny_patch16_224")
        images = torch.randn(4, 3, 224, 224)

        model.train()
        output = model(images)
        output.loss.backward()

        model.eval()
        output = model(images)
        features = output.embedding  # [B, D]; output.loss is None in eval
    """

    forward_fn = salt
    meta = META
    inputs = images

    def __init__(
        self,
        encoder_name: str = "vit_tiny_patch16_224",
        predictor_embed_dim: int = 384,
        predictor_depth: int = 12,
        predictor_num_heads: int = 16,
        num_targets: int = 4,
        context_scale: Tuple[float, float] = (0.85, 1.0),
        target_scale: Tuple[float, float] = (0.15, 0.2),
        context_aspect_ratio: Tuple[float, float] = (1.0, 1.0),
        target_aspect_ratio: Tuple[float, float] = (0.75, 1.5),
        teacher_state_dict: dict = None,
        pretrained: bool = False,
    ):
        super().__init__()

        # Frozen teacher
        teacher_encoder = MaskedEncoder(
            encoder_name, masking=None, pretrained=pretrained
        )
        if teacher_state_dict is not None:
            teacher_encoder.load_state_dict(teacher_state_dict)
        self.teacher = EvalOnly(teacher_encoder)

        # Trainable student (no masking — we handle it manually)
        self.student = MaskedEncoder(encoder_name, masking=None, pretrained=pretrained)

        embed_dim = self.student.embed_dim
        num_patches = self.student.default_grid_h * self.student.default_grid_w

        # Predictor with mask token for target queries
        self.predictor = FlexibleTransformer(
            input_dim=embed_dim,
            hidden_dim=predictor_embed_dim,
            output_dim=embed_dim,
            num_patches=num_patches,
            depth=predictor_depth,
            num_heads=predictor_num_heads,
            self_attn=True,
            cross_attn=False,
            add_mask_token=True,
            use_adaln=False,
            num_prefix_tokens=0,
            zero_init_output=False,
        )

        # Masking parameters
        self.num_targets = num_targets
        self.context_scale = context_scale
        self.target_scale = target_scale
        self.context_aspect_ratio = context_aspect_ratio
        self.target_aspect_ratio = target_aspect_ratio

        self.embed_dim = embed_dim

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str,
        encoder_name: str = "vit_tiny_patch16_224",
        **kwargs,
    ) -> "SALT":
        """Create SALT Stage 2 from a Stage 1 (MAE/VPixel) checkpoint.

        Loads the encoder weights from Stage 1 as the frozen teacher.

        :param ckpt_path: Path to Stage 1 checkpoint
        :param encoder_name: timm model name matching Stage 1
        :param kwargs: Additional arguments for SALT.__init__
        :return: SALT instance with teacher initialized from checkpoint
        """
        state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]

        # Extract encoder weights (handles both "encoder." prefix from MAE
        # and direct state dict)
        encoder_state = {}
        for k, v in state_dict.items():
            if k.startswith("encoder."):
                encoder_state[k.removeprefix("encoder.")] = v

        if not encoder_state:
            # Try using the state dict directly (e.g., if saved without prefix)
            encoder_state = state_dict

        return cls(
            encoder_name=encoder_name,
            teacher_state_dict=encoder_state,
            **kwargs,
        )
