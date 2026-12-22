"""Sub-JEPA: frozen-subspace regularization for action-conditioned world models.

An encoder (+ projector) embeds every observation of a trajectory, a causal
action-conditioned predictor predicts the next latent, and the latents are
pushed towards an isotropic Gaussian with the Epps-Pulley statistic applied in
frozen row-orthonormal subspaces. No EMA teacher; targets keep their gradients.

References:
    Zhao et al. "Sub-JEPA: Subspace Gaussian Regularization for Stable
    End-to-End World Models." 2026. https://arxiv.org/abs/2605.09241

Example::

    import torch
    import stable_pretraining as spt

    model = spt.SubJEPA("vit_tiny_patch16_224", action_dim=2)
    images = torch.randn(4, 3, 3, 224, 224)  # [batch, time, C, H, W]
    actions = torch.randn(4, 2, 2)  # [batch, time - 1, action_dim]
    output = model(images, actions)
    output.loss.backward()

    model.eval()
    features = model(torch.randn(4, 3, 224, 224)).embedding  # [4, embed_dim]
"""

from dataclasses import dataclass
from typing import Optional, Sequence, Union

import torch
from torch import nn
from transformers.utils import ModelOutput

from stable_pretraining import Module
from stable_pretraining.backbone import from_timm
from stable_pretraining.losses.subjepa import SubJEPALoss


@dataclass
class SubJEPAOutput(ModelOutput):
    """Output from the Sub-JEPA forward pass.

    :ivar loss: Prediction MSE + weighted regularization (0 without actions).
    :ivar embedding: Backbone features [B, T, E] (training) or [B, E] (eval).
    :ivar projection: Latents [B, T, D] fed to predictor and regularizer
        (None without actions).
    :ivar prediction: Predicted next latents [B, T - 1, D].
    :ivar target: Next latents [B, T - 1, D] (not detached).
    :ivar prediction_loss: Next-latent MSE.
    :ivar regularization_loss: Frozen-subspace Epps-Pulley statistic.
    """

    loss: torch.Tensor = None
    embedding: torch.Tensor = None
    projection: Optional[torch.Tensor] = None
    prediction: Optional[torch.Tensor] = None
    target: Optional[torch.Tensor] = None
    prediction_loss: Optional[torch.Tensor] = None
    regularization_loss: Optional[torch.Tensor] = None


def _build_projector(in_dim: int, dims: Sequence[int]) -> nn.Module:
    """LeWM projector: (Linear -> BatchNorm1d -> GELU) per hidden dim, then Linear."""
    dims = list(dims)
    if not dims:
        raise ValueError("projector_dims must contain at least the output dim")
    layers, prev = [], in_dim
    for dim in dims[:-1]:
        layers += [nn.Linear(prev, dim), nn.BatchNorm1d(dim), nn.GELU()]
        prev = dim
    layers.append(nn.Linear(prev, dims[-1]))
    return nn.Sequential(*layers)


class SubJEPAPredictor(nn.Module):
    """Causal action-conditioned transformer predicting the next latent per step.

    Args:
        embed_dim: Encoder output dimension.
        action_dim: Dimension of each continuous action.
        depth: Number of transformer layers.
        num_heads: Attention heads; must divide embed_dim.
        max_history: Maximum context length.

    Note:
        This compact default implements causal latent prediction. Exact LeWM
        architecture reproductions can supply their own predictor to SubJEPA.
    """

    def __init__(
        self,
        embed_dim: int,
        action_dim: int,
        depth: int = 3,
        num_heads: int = 6,
        max_history: int = 16,
    ) -> None:
        super().__init__()
        if min(embed_dim, action_dim, depth, num_heads, max_history) < 1:
            raise ValueError("predictor dimensions must be positive")
        if embed_dim % num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.action_encoder = nn.Sequential(
            nn.Linear(action_dim, embed_dim), nn.GELU(), nn.Linear(embed_dim, embed_dim)
        )
        self.position = nn.Parameter(torch.zeros(1, max_history, embed_dim))
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    embed_dim,
                    num_heads,
                    dim_feedforward=4 * embed_dim,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(depth)
            ]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim), nn.Linear(embed_dim, embed_dim)
        )

    def forward(self, embedding: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Predict next states from aligned latent/action histories.

        Args:
            embedding: Current latents [batch, history, embed_dim].
            action: Actions [batch, history, action_dim].

        Returns:
            Next-state predictions [batch, history, embed_dim].
        """
        length = embedding.shape[1]
        if length > self.position.shape[1]:
            raise ValueError("trajectory context exceeds max_history")
        x = embedding + self.action_encoder(action) + self.position[:, :length]
        mask = torch.ones(length, length, device=x.device, dtype=torch.bool).triu(1)
        for block in self.blocks:
            x = block(x, src_mask=mask)
        return self.head(x)


class SubJEPA(Module):
    """Sub-JEPA: action-conditioned latent world model with subspace SIGReg.

    Architecture (LeWM, on which the paper builds):
        - **Backbone**: timm encoder (CLS-pooled, ``num_classes=0``)
        - **Projector**: ``Linear -> BatchNorm1d -> GELU -> Linear`` MLP to the
          latent space (``(2048, 192)`` in the paper)
        - **Predictor**: causal action-conditioned transformer (compact default;
          pass ``predictor=`` for an exact LeWM ``ARPredictor``)
        - **Loss**: :class:`~stable_pretraining.losses.SubJEPALoss`

    :param encoder_name: timm model name or pre-built ``nn.Module`` returning
        ``[B, E]`` (the paper uses a ViT-tiny, ``"vit_tiny_patch16_224"``).
    :param projector_dims: Hidden + output dims of the projector; the output is
        the latent dimension ``D`` (192 in the paper). ``None`` uses the
        backbone features directly as latents.
    :param action_dim: Dimension of each (frame-skipped) action vector.
    :param predictor: Optional module ``(latents [B, L, D], actions [B, L, A])
        -> next latents [B, L, D]``; must be causal.
    :param num_subspaces: Frozen subspaces ``K`` (32 in the paper; 16 for PushT).
    :param subspace_dim: Subspace dimension (default ``D / K``).
    :param regularization_weight: Weight ``lambda`` (0.09, released config).
    :param num_projections: Random directions per subspace (1024).
    :param num_knots: Epps-Pulley quadrature nodes on ``[0, 3]`` (17).
    :param predictor_depth: Default predictor depth.
    :param num_heads: Default predictor attention heads (must divide ``D``).
    :param max_history: Maximum default predictor context length.
    :param low_resolution: Adapt first conv for low-res input.
    :param pretrained: Load pretrained timm weights.

    Note:
        ``model.optim`` defaults to the released recipe, AdamW with lr 5e-5 and
        weight decay 1e-3 (cosine schedule). ``model(batch, stage="fit")`` with a batch
        dict holding ``"image"`` ``[B, T, ...]`` and ``"action"``
        ``[B, T - 1, A]`` (a trailing ``[B, T, A]`` is accepted) is the
        :class:`~stable_pretraining.Manager` entry point.
    """

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_dims: Optional[Sequence[int]] = (2048, 192),
        action_dim: int = 2,
        predictor: Optional[nn.Module] = None,
        num_subspaces: int = 32,
        subspace_dim: Optional[int] = None,
        regularization_weight: float = 0.09,
        num_projections: int = 1024,
        num_knots: int = 17,
        predictor_depth: int = 3,
        num_heads: int = 6,
        max_history: int = 16,
        low_resolution: bool = False,
        pretrained: bool = False,
    ):
        super().__init__()
        if action_dim < 1:
            raise ValueError("action_dim must be positive")

        if isinstance(encoder_name, str):
            self.backbone = from_timm(
                encoder_name,
                num_classes=0,
                low_resolution=low_resolution,
                pretrained=pretrained,
            )
        else:
            self.backbone = encoder_name

        with torch.no_grad():
            feature_dim = self.backbone(torch.zeros(1, 3, 224, 224)).shape[-1]
        self.feature_dim = feature_dim

        if projector_dims is None:
            self.projector = nn.Identity()
            embed_dim = feature_dim
        else:
            self.projector = _build_projector(feature_dim, projector_dims)
            embed_dim = list(projector_dims)[-1]
        self.embed_dim = embed_dim
        self.action_dim = action_dim

        self.predictor = (
            predictor
            if predictor is not None
            else SubJEPAPredictor(
                embed_dim, action_dim, predictor_depth, num_heads, max_history
            )
        )
        self.subjepa_loss = SubJEPALoss(
            embed_dim,
            num_subspaces,
            subspace_dim,
            regularization_weight,
            num_projections,
            num_knots,
        )
        # Released recipe: AdamW, lr 5e-5, weight decay 1e-3 (no scheduler key:
        # Module falls back to CosineAnnealingLR; LeWM uses warmup + cosine).
        self.optim = {"optimizer": {"type": "AdamW", "lr": 5e-5, "weight_decay": 1e-3}}

    def forward(
        self,
        images: Union[torch.Tensor, dict],
        actions: Optional[torch.Tensor] = None,
        stage: Optional[str] = None,
    ) -> Union[SubJEPAOutput, dict]:
        """Run Sub-JEPA on a trajectory, or embed single observations.

        :param images: Trajectories ``[B, T, ...]`` (``T >= 2``) when
            ``actions`` is given, otherwise single observations ``[B, ...]``.
            A batch dict (with ``stage``) runs a logged training/eval step.
        :param actions: Actions ``[B, T - 1, A]`` (or ``[B, T, A]``, the last
            one unused). ``None`` only embeds ``images`` (eval, loss 0). With a
            batch dict, a string here is taken as the stage
            (``model(batch, "fit")``, as :class:`OnlineProbe` calls it).
        :param stage: Module stage, required with a batch dict.
        :return: :class:`SubJEPAOutput` (a dict for a batch dict input).
        """
        if isinstance(images, dict):
            if stage is None:
                stage = actions if isinstance(actions, str) else None
            if stage is None:
                raise ValueError(
                    "A batch dict needs a stage, e.g. model(batch, stage='fit')."
                )
            return self._step(images, stage)

        if actions is None:
            embedding = self.backbone(images)
            return SubJEPAOutput(
                loss=torch.zeros((), device=embedding.device, dtype=embedding.dtype),
                embedding=embedding,
            )

        if images.ndim < 3 or images.shape[1] < 2:
            raise ValueError("images must have shape [batch, time >= 2, ...]")
        batch_size, length = images.shape[:2]
        if (
            actions.ndim != 3
            or actions.shape[0] != batch_size
            or actions.shape[1] not in (length - 1, length)
            or actions.shape[-1] != self.action_dim
        ):
            raise ValueError(
                "actions must have shape [batch, time - 1 (or time), action_dim]"
            )
        embedding = self.backbone(images.flatten(0, 1))
        projection = self.projector(embedding).reshape(batch_size, length, -1)
        target = projection[:, 1:]
        prediction = self.predictor(projection[:, :-1], actions[:, : length - 1])
        losses = self.subjepa_loss(prediction, target, projection)
        return SubJEPAOutput(
            loss=losses["loss"],
            embedding=embedding.reshape(batch_size, length, -1),
            projection=projection,
            prediction=prediction,
            target=target,
            prediction_loss=losses["prediction_loss"],
            regularization_loss=losses["regularization_loss"],
        )

    def _step(self, batch: dict, stage: str) -> dict:
        """Logged step on a batch dict, as called by :class:`~stable_pretraining.Module`."""
        actions = batch.get("action")
        if actions is None and stage in ("train", "fit"):
            raise ValueError("Sub-JEPA training requires an action trajectory")
        # Call the class's own tensor path, not ``self(...)``: callbacks such as
        # OnlineProbe replace the instance ``forward`` with a batch-dict wrapper.
        output = type(self).forward(self, batch["image"], actions)
        if actions is not None:
            self.log_dict(
                {
                    f"{stage}/{key}": output[key].detach()
                    for key in ("loss", "prediction_loss", "regularization_loss")
                },
                on_step=stage in ("train", "fit"),
                on_epoch=True,
                sync_dist=True,
                batch_size=len(batch["image"]),
            )
        return dict(output)
