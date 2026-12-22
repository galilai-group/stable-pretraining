"""IWM: Image World Models.

Extends I-JEPA so the predictor also learns to apply photometric
transformations in latent space: it predicts the representation of a target
view from a masked, corrupted source view, conditioned on the action mapping
one to the other.

References:
    Garrido et al. "Learning and Leveraging World Models in Visual
    Representation Learning." 2024.
    https://arxiv.org/abs/2403.00504

Example::

    from stable_pretraining.methods import IWM

    # Default predictor (18 x 384) is the paper's IWM^Equi_{18,384} configuration
    model = IWM("vit_base_patch16_224")

    # On tensors: returns an IWMOutput
    output = model(source, target, action)
    output.loss.backward()

    # On a batch dict (what Manager does): MultiViewTransform({"source": ...,
    # "target": ...}) followed by transforms.IWMAction(). For a full training
    # script (TeacherStudentCallback, Manager), see
    # benchmarks/imagenet10/iwm-vit-small.py.
    batch = {"source": {"image": source}, "target": {"image": target}, "action": action}
    output = model(batch, stage="fit")
    output["loss"].backward()

    # Get encoder for downstream tasks
    encoder = model.encoder.student
"""

from dataclasses import dataclass
from typing import Optional, Tuple, Union

import math
import torch
import torch.nn as nn
from transformers.utils import ModelOutput

from stable_pretraining.backbone import (
    FlexibleTransformer,
    IJEPAMasking,
    MaskedEncoder,
    TeacherStudentWrapper,
)
from stable_pretraining import Module
from stable_pretraining.forward import _iwm_embed, _iwm_step, iwm


@dataclass
class IWMOutput(ModelOutput):
    """Output from the IWM forward pass on tensors.

    :ivar loss: MSE between predictions and layer-normed teacher targets (0 in eval)
    :ivar embedding: Mean-pooled student features [B, D]: of the target view
        in training, of the (only) input view otherwise
    :ivar predictions: Predicted representations at the masked positions
        [B, N_tgt, D] (training only)
    :ivar targets: Teacher representations at the masked positions
        [B, N_tgt, D] (training only)
    """

    loss: torch.Tensor = None
    embedding: torch.Tensor = None
    predictions: Optional[torch.Tensor] = None
    targets: Optional[torch.Tensor] = None


class IWM(Module):
    """IWM: Image World Models.

    Architecture:
        - **Encoder** (student): encodes the visible patches of the source view
        - **Target encoder** (teacher): EMA copy, encodes the full target view
        - **Predictor** (world model): predicts the target representation at the
          masked positions, with mask tokens conditioned on the action

    The source is masked with the union of ``num_targets`` blocks; the context is
    every other patch. Mask tokens are conditioned on the action by feature
    conditioning: concatenated with it after positional embedding and mixed by a
    3-layer MLP (Appendix A.1). The loss is the mean squared error to the teacher
    representation, layer-normed as in the I-JEPA implementation.

    :param encoder_name: timm ViT model name or pre-instantiated ViT ``nn.Module``
        (wrapped in a :class:`MaskedEncoder`, so ViTs only)
    :param predictor_embed_dim: Predictor hidden dimension (default: 384)
    :param predictor_depth: Number of predictor blocks (default: 18, the paper's
        IWM^Equi_{18,384} configuration; deeper predictors more reliably learn an
        equivariant world model)
    :param action_dim: Size of the action vector (default: 7, as produced by
        :class:`~stable_pretraining.data.transforms.IWMAction`)
    :param num_targets: Number of masked blocks (default: 4)
    :param target_scale: (min, max) fraction of patches per masked block
    :param target_aspect_ratio: (min, max) aspect ratio of masked blocks
    :param ema_decay_start: Initial EMA decay (default: 0.996)
    :param ema_decay_end: Final EMA decay (default: 1.0)
    :param pretrained: Load pretrained encoder weights

    Example::

        model = IWM("vit_base_patch16_224")
        source = torch.randn(4, 3, 224, 224)
        target = torch.randn(4, 3, 224, 224)
        action = torch.randn(4, 7)

        # Training mode: predicts the target at the masked source positions
        model.train()
        output = model(source, target, action)
        output.loss.backward()

        # Embedding only (no target, or eval mode): encodes all patches
        features = model(source).embedding  # [B, D]

        # Batch dict + stage, as called by Manager: returns a dict
        batch = {
            "source": {"image": source},
            "target": {"image": target},
            "action": action,
        }
        output = model(batch, stage="fit")

    Note:
        - Use :class:`TeacherStudentCallback` to handle EMA updates automatically
        - Access trained encoder via ``model.encoder.student``
    """

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        predictor_embed_dim: int = 384,
        predictor_depth: int = 18,
        action_dim: int = 7,
        num_targets: int = 4,
        target_scale: Tuple[float, float] = (0.15, 0.2),
        target_aspect_ratio: Tuple[float, float] = (0.75, 1.5),
        ema_decay_start: float = 0.996,
        ema_decay_end: float = 1.0,
        pretrained: bool = False,
    ):
        super().__init__()

        # Encoder with EMA wrapper (enables TeacherStudentCallback)
        base_encoder = MaskedEncoder(
            encoder_name,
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

        # Feature conditioning (Appendix A.1): [mask token + pos, action] -> mask token
        action_mlp = nn.Sequential(
            nn.Linear(predictor_embed_dim + action_dim, predictor_embed_dim),
            nn.ReLU(),
            nn.Linear(predictor_embed_dim, predictor_embed_dim),
            nn.ReLU(),
            nn.Linear(predictor_embed_dim, predictor_embed_dim),
        )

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
            query_cond_net=action_mlp,
        )

        # Mask = union of target blocks (may overlap); context = all other patches (A.1)
        self.masking = IJEPAMasking(
            num_targets=num_targets,
            target_scale=target_scale,
            target_aspect_ratio=target_aspect_ratio,
            context_scale=(1.0, 1.0),
            allow_target_overlap=True,
        )

        self.embed_dim = embed_dim
        self._fix_init_weight()

    def forward(
        self,
        source: Union[torch.Tensor, dict],
        target: Optional[Union[torch.Tensor, str]] = None,
        action: Optional[torch.Tensor] = None,
        stage: Optional[str] = None,
    ) -> Union[IWMOutput, dict]:
        """Run IWM on a source/target pair, a single view, or a batch dict.

        Called as ``model(batch, stage="fit")`` (or ``model(batch, "fit")``),
        the way :class:`~stable_pretraining.Module` steps and callbacks call
        it, it runs :func:`stable_pretraining.forward.iwm` on the batch dict
        and returns its output dict, so the class trains with
        :class:`~stable_pretraining.Manager`. Called on image tensors, it
        returns an :class:`IWMOutput`: in training mode with ``target`` and
        ``action`` it computes the loss; with ``target=None`` or in eval mode
        it only embeds ``source`` with the student (loss 0).

        Args:
            source: Source view images [B, C, H, W], or a batch dict
                ``{"source": view, "target": view, "action": [B, A]}`` (training)
                / ``{"image": ...}`` (evaluation).
            target: Target view images [B, C, H, W] (or the stage, when
                ``source`` is a batch dict and the stage is passed positionally).
            action: Action mapping the source to the target [B, A], as built
                by :class:`~stable_pretraining.data.transforms.IWMAction`.
            stage: Training stage, required with a batch dict.

        Returns:
            The :func:`~stable_pretraining.forward.iwm` dict for a batch dict,
            else an :class:`IWMOutput`.
        """
        if isinstance(source, dict):
            if stage is None and isinstance(target, str):
                stage = target
            if stage is None:
                raise ValueError(
                    "A batch dict needs a stage, e.g. model(batch, stage='fit')."
                )
            return iwm(self, source, stage)

        if target is None or not self.training:
            embedding = _iwm_embed(self, source)
            return IWMOutput(
                loss=torch.zeros((), device=embedding.device, dtype=embedding.dtype),
                embedding=embedding,
            )
        if action is None:
            raise ValueError("IWM needs the action between source and target.")
        return IWMOutput(**_iwm_step(self, source, target, action))

    def _fix_init_weight(self):
        """Rescale attention proj and MLP output weights by depth, matching I-JEPA init from the repo."""

        def rescale(param, layer_id):
            param.div_(math.sqrt(2.0 * layer_id))

        for encoder in (self.encoder.student, self.encoder.teacher):
            for layer_id, block in enumerate(encoder.vit.blocks):
                rescale(block.attn.proj.weight.data, layer_id + 1)
                rescale(block.mlp.fc2.weight.data, layer_id + 1)

        for layer_id, block in enumerate(self.predictor.blocks):
            rescale(block.attn.proj.weight.data, layer_id + 1)
            rescale(block.mlp.fc2.weight.data, layer_id + 1)
