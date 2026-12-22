"""Rectified LpJEPA: invariance and rectified distribution matching.

Self-supervised learning by aligning the rectified projections of two
augmented views. Rectified Distribution Matching Regularization (RDMReg)
matches each view's distribution to a product of rectified generalized
Gaussian distributions using the squared sliced 2-Wasserstein distance.

References:
    Kuang et al. "Rectified LpJEPA: Joint-Embedding Predictive Architectures
    with Sparse and Maximum-Entropy Representations." 2026.
    https://arxiv.org/abs/2602.01456
"""

from dataclasses import dataclass
from typing import Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.utils import ModelOutput

from stable_pretraining import Module
from stable_pretraining.backbone import from_timm
from stable_pretraining.forward import lpjepa as lpjepa_forward
from stable_pretraining.losses import RDMReg


@dataclass
class LpJEPAOutput(ModelOutput):
    """Output from the LpJEPA forward pass on image tensors.

    :ivar loss: ``inv_weight * inv_loss + rdmreg_weight * rdmreg_loss``
        (0 when only one view is given)
    :ivar embedding: Backbone features [B, D] for one view, [2B, D] for two
    :ivar projection: Rectified projections [2B, P] (None for one view)
    :ivar inv_loss: Unweighted two-view MSE (None for one view)
    :ivar rdmreg_loss: Unweighted RDMReg term (None for one view)
    """

    loss: torch.Tensor = None
    embedding: torch.Tensor = None
    projection: Optional[torch.Tensor] = None
    inv_loss: Optional[torch.Tensor] = None
    rdmreg_loss: Optional[torch.Tensor] = None


def _lpjepa_projector(in_dim: int, dims: Sequence[int]) -> nn.Sequential:
    """MLP ``Linear -> BN -> ReLU -> ... -> Linear``; forward applies the final ReLU."""
    if len(dims) < 1:
        raise ValueError("projector_dims must contain at least the output dim")
    layers = []
    prev = in_dim
    for i, dim in enumerate(dims):
        layers.append(nn.Linear(prev, dim))
        if i < len(dims) - 1:
            layers += [nn.BatchNorm1d(dim), nn.ReLU()]
        prev = dim
    return nn.Sequential(*layers)


class LpJEPA(Module):
    """Rectified LpJEPA: two-view invariance + RDMReg.

    Architecture:
        - **Encoder**: timm backbone (or any module) producing features [B, D].
        - **Projector**: MLP followed by ReLU, producing projections [B, P].
        - **Loss**: ``inv_weight * MSE + rdmreg_weight * RDMReg``.

    Both losses operate on rectified projections of two augmented views.
    Defaults follow the paper's ImageNet-100 setup (Appendix L.2/L.5):
    a ``2048-2048-2048`` projector, weights 25/125 and 8192 slices.

    :param encoder_name: timm model name or a pre-built ``nn.Module`` returning
        ``[B, D]`` features.
    :param projector_dims: Hidden + output dims of the projector MLP
        (default ``(2048, 2048, 2048)``).
    :param inv_weight: Weight of the invariance MSE term (default 25.0).
    :param rdmreg_weight: Weight of the distribution-matching term (default 125.0).
    :param n_slices: Random projection directions for RDMReg (default 8192).
    :param p: Positive target shape parameter. ``1`` gives Laplace and ``2``
        gives Gaussian samples before rectification (default 1.0).
    :param mu: Target location before rectification (default 0.0).
    :param sigma: Target scale before rectification. When ``None``, choose
        the scale that gives the unrectified distribution unit variance.
    :param low_resolution: Adapt the first conv for low-resolution input.
    :param pretrained: Load pretrained timm weights.

    Example::

        model = spt.LpJEPA(
            "resnet18",
            projector_dims=(512, 512, 512),
            rdmreg_weight=250.0,
            low_resolution=True,
        )
        out = model(v1, v2)  # LpJEPAOutput
        out.loss.backward()
        # spt.Manager / OnlineProbe call the batch-dict path:
        state = model(batch, stage="fit")  # spt.forward.lpjepa
    """

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_dims: Sequence[int] = (2048, 2048, 2048),
        inv_weight: float = 25.0,
        rdmreg_weight: float = 125.0,
        n_slices: int = 8192,
        p: float = 1.0,
        mu: float = 0.0,
        sigma: Optional[float] = None,
        low_resolution: bool = False,
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        self.inv_weight = inv_weight
        self.rdmreg_weight = rdmreg_weight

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
            embed_dim = self.backbone(torch.zeros(1, 3, 224, 224)).shape[-1]
        self.embed_dim = embed_dim

        self.projector = _lpjepa_projector(embed_dim, list(projector_dims))
        self.rdmreg = RDMReg(num_slices=n_slices, p=p, mu=mu, sigma=sigma)

    def forward(
        self,
        view1: Union[torch.Tensor, dict],
        view2: Optional[Union[torch.Tensor, str]] = None,
        stage: Optional[str] = None,
    ) -> Union[LpJEPAOutput, dict]:
        """Run LpJEPA on two views, or on a batch dict with a stage.

        Called as ``model(batch, stage="fit")`` (or ``model(batch, "fit")``,
        as :class:`~stable_pretraining.callbacks.OnlineProbe` does), it runs
        :func:`~stable_pretraining.forward.lpjepa` on the batch dict and
        returns its output dict, so the class trains with
        :class:`~stable_pretraining.Manager`. Called on image tensors, it
        returns an :class:`LpJEPAOutput`; with ``view2=None`` it only embeds
        ``view1`` and the loss is zero.
        """
        if isinstance(view1, dict):
            if stage is None and isinstance(view2, str):
                stage = view2
            if stage is None:
                raise ValueError(
                    "A batch dict needs a stage, e.g. model(batch, stage='fit')."
                )
            return lpjepa_forward(self, view1, stage)

        if view2 is None:
            embedding = self.backbone(view1)
            return LpJEPAOutput(
                loss=torch.zeros((), device=embedding.device, dtype=embedding.dtype),
                embedding=embedding,
            )

        h1 = self.backbone(view1)
        h2 = self.backbone(view2)
        z1 = self.projector(h1).relu()
        z2 = self.projector(h2).relu()
        inv_loss = F.mse_loss(z1, z2)
        rdmreg_loss = self.rdmreg(z1, z2)
        return LpJEPAOutput(
            loss=self.inv_weight * inv_loss + self.rdmreg_weight * rdmreg_loss,
            embedding=torch.cat([h1, h2], dim=0),
            projection=torch.cat([z1, z2], dim=0),
            inv_loss=inv_loss,
            rdmreg_loss=rdmreg_loss,
        )
