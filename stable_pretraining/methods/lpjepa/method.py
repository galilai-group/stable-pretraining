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

from typing import Optional, Sequence, Union

import torch
import torch.nn as nn

from stable_pretraining.backbone import from_timm
from stable_pretraining.methods._base import Method, MethodOutput

from .forward import lpjepa
from .loss import RDMReg
from .meta import META

__all__ = ["LpJEPA", "LpJEPAOutput"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
LpJEPAOutput = MethodOutput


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


class LpJEPA(Method):
    """Rectified LpJEPA: two-view invariance + RDMReg :cite:`kuang2026rectified`.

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
        out = model(v1, v2)  # MethodOutput (runs spt.forward.lpjepa)
        out.loss.backward()
        # spt.Manager / OnlineProbe call the batch-dict path:
        state = model(batch, stage="fit")  # spt.forward.lpjepa
    """

    forward_fn = lpjepa
    meta = META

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
