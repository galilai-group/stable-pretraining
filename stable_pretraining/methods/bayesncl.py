"""BayesNCL: Bayesian Gated Non-Negative Contrastive Learning.

Reference: https://arxiv.org/abs/2605.28441
Code: https://github.com/Peng-Cui-2003/BayesNCL

Example::

    import torch
    import stable_pretraining as spt

    model = spt.BayesNCL(encoder_name="resnet18", low_resolution=True)
    view1, view2 = torch.randn(2, 3, 32, 32), torch.randn(2, 3, 32, 32)
    output = model(view1, view2)
    output.loss.backward()

    model.eval()
    features = model(view1).embedding
"""

from dataclasses import dataclass
from typing import Optional, Sequence, Union

import torch
import torch.nn as nn
from transformers.utils import ModelOutput

from stable_pretraining import Module
from stable_pretraining.backbone import from_timm
from stable_pretraining.forward import _bayesncl_objective, bayesncl
from stable_pretraining.losses import BayesNCLLoss


@dataclass
class BayesNCLOutput(ModelOutput):
    """Output from a BayesNCL forward pass.

    Attributes:
        loss: Scalar objective, or zero for embedding-only evaluation.
        embedding: Encoder features, shaped [2B, D] for paired views or [B, D].
        projection: Normalized gated projections [2B, P] (None for a single view).
        gate_probabilities: Sigmoid gate probabilities [2B, P] (None for a single
            view).
    """

    loss: torch.Tensor = None
    embedding: torch.Tensor = None
    projection: Optional[torch.Tensor] = None
    gate_probabilities: Optional[torch.Tensor] = None


class BayesNCL(Module):
    """BayesNCL: contrastive learning with nonnegative, binary-gated projections.

    Architecture:
        - **Backbone**: any feature extractor producing a flat [B, D] embedding
        - **Projector**: 2-layer MLP; its output is made nonnegative (ReLU values,
          GELU gradients) and L2-normalized
        - **Gating head**: 2-layer MLP on the *detached* encoder features whose
          sigmoid probabilities are thresholded into binary gates (straight-through)
        - **Loss**: NT-Xent on the renormalized gated projections plus a weighted
          Bernoulli KL between the gate probabilities and a ``Bern(prior)`` prior

    :param encoder_name: timm model name (e.g. ``"vit_small_patch16_224"``,
        ``"resnet18"``) or a pre-instantiated ``nn.Module`` whose ``forward``
        returns a ``[B, D]`` tensor.
    :param projector_dims: Hidden and output dimensions shared by the projector
        and the gating head. ``(2048, 256)`` is the paper's CIFAR setting.
    :param temperature: NT-Xent temperature (0.2 in the reference recipe).
    :param kl_weight: Weight of the Bernoulli KL penalty (paper: ``3e-5``).
    :param prior_probability: Prior probability of an open gate (paper: 0.8 on
        CIFAR, 0.6 on ImageNet-100).
    :param gate_temperature: Temperature of the sigmoid gate probabilities.
    :param gate_threshold: Probability above which a gate is open (paper: 0.5).
    :param low_resolution: Adapt first conv for 32x32 inputs (CIFAR-style).
    :param pretrained: Load pretrained timm weights for the encoder.

    Note:
        The paper trains the gating head with its own optimizer at 0.25x the
        representation learning rate (LARS, 0.4 / 0.1 on CIFAR). Without an
        ``optim`` attribute the class falls back to the library default (one
        AdamW optimizer with cosine decay); set two optimizers explicitly::

            model.optim = {
                "representation": {
                    "modules": "backbone|projector",
                    "optimizer": {"type": "LARS", "lr": 0.4, "weight_decay": 1e-4},
                },
                "gates": {
                    "modules": "gating_head",
                    "optimizer": {"type": "LARS", "lr": 0.1, "weight_decay": 1e-4},
                },
            }

        The reference recipe also uses a linear-warmup cosine schedule; see
        ``benchmarks/cifar10/bayesncl-resnet18.py`` for the full configuration.

    Example::

        model = BayesNCL(encoder_name="resnet18", low_resolution=True)
        v1, v2 = torch.randn(8, 3, 32, 32), torch.randn(8, 3, 32, 32)
        out = model(v1, v2)
        out.loss.backward()

        # eval: single view, no loss
        model.eval()
        features = model(v1).embedding  # [8, 512]
    """

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_dims: Sequence[int] = (2048, 256),
        temperature: float = 0.2,
        kl_weight: float = 3e-5,
        prior_probability: float = 0.8,
        gate_temperature: float = 1.0,
        gate_threshold: float = 0.5,
        low_resolution: bool = False,
        pretrained: bool = False,
    ):
        super().__init__()
        if len(projector_dims) != 2:
            raise ValueError("projector_dims must be a (hidden, output) tuple")

        if isinstance(encoder_name, str):
            self.backbone = from_timm(
                encoder_name,
                num_classes=0,
                low_resolution=low_resolution,
                pretrained=pretrained,
            )
        else:
            self.backbone = encoder_name

        # Detect embedding dimension by running a tiny dummy input
        with torch.no_grad():
            embed_dim = self.backbone(torch.zeros(1, 3, 224, 224)).shape[-1]
        self.embed_dim = embed_dim

        hidden_dim, output_dim = projector_dims
        self.projector = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )
        self.gating_head = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )
        self.gate_temperature = gate_temperature
        self.gate_threshold = gate_threshold
        self.bayesncl_loss = BayesNCLLoss(
            temperature=temperature,
            kl_weight=kl_weight,
            prior_probability=prior_probability,
        )

    def forward(
        self,
        view1: Union[torch.Tensor, dict],
        view2: Optional[torch.Tensor] = None,
        stage: Optional[str] = None,
    ) -> Union[BayesNCLOutput, dict]:
        """Run BayesNCL on two views, or on a batch dict with a stage.

        Called as ``model(batch, stage="fit")``, the way
        :class:`~stable_pretraining.Module` training and validation steps call
        it, it runs :func:`~stable_pretraining.forward.bayesncl` on the batch
        dict and returns its output dict, so the class trains with
        :class:`~stable_pretraining.Manager`. Called on image tensors, it
        returns a :class:`BayesNCLOutput`; with ``view2=None`` it only embeds
        ``view1`` (loss zero).

        :param view1: First augmented view [B, C, H, W] (or single view at
            eval), or a batch dict.
        :param view2: Second augmented view [B, C, H, W].
        :param stage: Stage name, required with a batch dict.
        :return: :class:`BayesNCLOutput` for tensors, the forward dict for a batch.
        """
        if isinstance(view1, dict):
            # Wrappers such as OnlineProbe call ``forward(batch, stage)``
            # positionally, so the stage then arrives as ``view2``.
            if stage is None and isinstance(view2, str):
                stage = view2
            if stage is None:
                raise ValueError(
                    "A batch dict needs a stage, e.g. model(batch, stage='fit')."
                )
            return bayesncl(self, view1, stage)

        if view2 is None:
            embedding = self.backbone(view1)
            return BayesNCLOutput(
                loss=torch.zeros((), device=embedding.device, dtype=embedding.dtype),
                embedding=embedding,
                projection=None,
                gate_probabilities=None,
            )

        if view1.size(0) != view2.size(0):
            raise ValueError("BayesNCL views must have matching batch sizes")
        embedding = torch.cat([self.backbone(view1), self.backbone(view2)], dim=0)
        projection, gate_probabilities, loss = _bayesncl_objective(self, embedding)
        return BayesNCLOutput(
            loss=loss,
            embedding=embedding,
            projection=projection,
            gate_probabilities=gate_probabilities,
        )
