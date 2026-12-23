"""LeWorldModel (LeWM): an action-conditioned JEPA world model.

Every frame of a clip is encoded (ViT CLS token -> MLP projector) into a latent
``z_t``; an autoregressive, action-conditioned transformer predicts
``z_{t+num_preds}`` from the first ``history_size`` latents and actions. The
objective is the latent prediction MSE plus ``sigreg_weight`` times SIGReg, the
sliced Epps-Pulley statistic that pushes each time step's batch of latents
toward an isotropic Gaussian. Context and target latents both receive gradients
(no stop-gradient, no EMA).

References:
    Maes, Le Lidec, Scieur, LeCun, Balestriero. "LeWorldModel: Stable
    End-to-End Joint-Embedding Predictive Architecture from Pixels." 2026.
    https://arxiv.org/abs/2603.19312
    Official code: https://github.com/lucas-maes/le-wm
"""

from typing import Sequence, Union

import torch
import torch.nn as nn

from stable_pretraining.backbone import from_timm
from stable_pretraining.losses.world_model import LeWMLoss
from stable_pretraining.methods._base import Method, MethodOutput

from .components.architecture import (
    MLP,
    ARPredictor,
    Embedder,
    SIGReg,
)
from .components.jepa import JEPA, encode_frames
from .forward import lewm
from .meta import META

__all__ = ["LeWM", "LeWMOutput"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
LeWMOutput = MethodOutput


def _pixels_and_action(pixels, action=None) -> dict:
    """Pack ``model(pixels, action)`` into the batch dict of :func:`lewm`."""
    batch = {"pixels": pixels}
    if action is not None:
        batch["action"] = action
    return batch


class LeWM(Method):
    """LeWorldModel: JEPA world model trained with prediction MSE + SIGReg :cite:`maes2026lewm`.

    Defaults follow the official ``config/train/lewm.yaml``: projector and
    prediction head ``D_enc -> 2048 -> 192`` with BatchNorm, a 6-layer
    AdaLN-zero predictor (16 heads of 64, MLP 2048, dropout 0.1),
    ``history_size=3``, ``num_preds=1``, SIGReg weight 0.09 with 17 knots and
    1024 projections. The official encoder is a HuggingFace ViT-Tiny with patch
    size 14 (pass ``spt.backbone.utils.vit_hf("tiny", patch_size=14,
    use_mask_token=False)`` as ``encoder_name``); the default timm
    ``vit_tiny_patch16_224`` is the closest timm model.

    :param encoder_name: timm model name or pre-built ``nn.Module``; a
        HuggingFace ``PreTrainedModel`` is read through the CLS token of
        ``last_hidden_state``.
    :param action_dim: Size of one action input, i.e. ``frameskip * raw action
        dim`` (default 10, PushT in the official config).
    :param projector_dims: ``(hidden, output)`` of the projector and of the
        prediction head; ``output`` is the latent size (default ``(2048, 192)``).
    :param history_size: Number of context frames (default 3).
    :param num_preds: Prediction offset in frames (default 1). Clips must have
        ``history_size + num_preds`` frames.
    :param predictor_depth: Predictor transformer depth (default 6).
    :param predictor_heads: Predictor attention heads (default 16).
    :param predictor_dim_head: Predictor head size (default 64).
    :param predictor_mlp_dim: Predictor MLP size (default 2048).
    :param predictor_dropout: Predictor dropout (default 0.1).
    :param sigreg_weight: SIGReg weight (default 0.09).
    :param sigreg_knots: SIGReg quadrature nodes (default 17).
    :param sigreg_num_proj: SIGReg random projections (default 1024).
    :param low_resolution: Adapt first conv for low-res input.
    :param pretrained: Load pretrained timm weights.

    Note:
        SIGReg statistics are per process under DDP, as in the official
        single-GPU implementation.

    Example:
        ::

            model = LeWM("vit_tiny_patch16_224", action_dim=25)
            model.optim = {
                "optimizer": {"type": "AdamW", "lr": 5e-5, "weight_decay": 1e-3}
            }
            # batches: {"pixels": [B, T, C, H, W], "action": [B, T, action_dim]}
            spt.Manager(trainer=trainer, module=model, data=data)()

            # on tensors: a clip [B, T, C, H, W] and actions [B, T, action_dim]
            out = model(pixels, action)  # out.loss, out.embedding [B, T, D]
            out = model(pixels)  # no actions: embedding only
    """

    forward_fn = lewm
    meta = META
    inputs = _pixels_and_action

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_tiny_patch16_224",
        action_dim: int = 10,
        projector_dims: Sequence[int] = (2048, 192),
        history_size: int = 3,
        num_preds: int = 1,
        predictor_depth: int = 6,
        predictor_heads: int = 16,
        predictor_dim_head: int = 64,
        predictor_mlp_dim: int = 2048,
        predictor_dropout: float = 0.1,
        sigreg_weight: float = 0.09,
        sigreg_knots: int = 17,
        sigreg_num_proj: int = 1024,
        low_resolution: bool = False,
        pretrained: bool = False,
    ):
        super().__init__()

        if isinstance(encoder_name, str):
            encoder = from_timm(
                encoder_name,
                num_classes=0,
                low_resolution=low_resolution,
                pretrained=pretrained,
            )
        else:
            encoder = encoder_name

        with torch.no_grad():
            embed_dim = encode_frames(encoder, torch.zeros(1, 3, 224, 224)).shape[-1]
        self.embed_dim = embed_dim

        if len(projector_dims) != 2:
            raise ValueError("projector_dims must be a (hidden, output) tuple")
        proj_hidden, latent_dim = projector_dims

        self.model = JEPA(
            encoder=encoder,
            predictor=ARPredictor(
                num_frames=history_size,
                depth=predictor_depth,
                heads=predictor_heads,
                mlp_dim=predictor_mlp_dim,
                input_dim=latent_dim,
                hidden_dim=latent_dim,
                output_dim=latent_dim,
                dim_head=predictor_dim_head,
                dropout=predictor_dropout,
                emb_dropout=0.0,
            ),
            action_encoder=Embedder(input_dim=action_dim, emb_dim=latent_dim),
            projector=MLP(
                input_dim=embed_dim,
                hidden_dim=proj_hidden,
                output_dim=latent_dim,
                norm_fn=nn.BatchNorm1d,
            ),
            pred_proj=MLP(
                input_dim=latent_dim,
                hidden_dim=proj_hidden,
                output_dim=latent_dim,
                norm_fn=nn.BatchNorm1d,
            ),
        )
        self.history_size = history_size
        self.num_preds = num_preds
        self.loss_fn = LeWMLoss(
            sigreg=SIGReg(knots=sigreg_knots, num_proj=sigreg_num_proj),
            sigreg_weight=sigreg_weight,
        )
