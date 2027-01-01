"""MMCR: Maximum Manifold Capacity Representations.

Self-supervised learning by maximizing the nuclear norm of the matrix of
per-sample view centroids (optionally minus a weighted per-sample nuclear
norm), computed on L2-normalized projections of two or more views.

References:
    Yerxa et al. "Learning Efficient Coding of Natural Images with Maximum
    Manifold Capacity Representations." NeurIPS 2023.
    https://arxiv.org/abs/2303.03307

Example::

    import torch
    import stable_pretraining as spt

    model = spt.MMCR(encoder_name="resnet18", low_resolution=True)
    view1 = torch.randn(4, 3, 32, 32)
    view2 = torch.randn(4, 3, 32, 32)
    output = model(view1, view2)  # or model([view1, view2, view3, ...])
    output.loss.backward()

    # Batch dicts (Manager / OnlineProbe): stage by keyword or positionally
    batch = {"views": [{"image": view1}, {"image": view2}]}
    state = model(batch, "fit")

    model.eval()
    features = model(view1).embedding
"""

from typing import Sequence, Union

import torch
import torch.nn as nn

from stable_pretraining.backbone import from_timm
from stable_pretraining.methods._base import Method, MethodOutput
from stable_pretraining.methods._common import _two_views_or_list

from .forward import mmcr
from .loss import MMCRLoss
from .meta import META

__all__ = ["MMCR", "MMCROutput"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
MMCROutput = MethodOutput


def _build_projector(in_dim: int, dims: Sequence[int]) -> nn.Module:
    """MMCR projector: (Linear -> BN -> ReLU) per hidden width, then Linear.

    All linear layers are bias-free, as in the CIFAR benchmark of the
    contributed implementation (``512 -> 512 -> 128`` on ResNet-18).

    :param in_dim: Backbone output dimension.
    :param dims: Hidden and output dimensions, e.g. ``(512, 128)``.
    """
    if len(dims) < 1:
        raise ValueError("projector_dims must contain at least one entry")
    layers = []
    prev = in_dim
    for dim in dims[:-1]:
        layers += [nn.Linear(prev, dim, bias=False), nn.BatchNorm1d(dim), nn.ReLU()]
        prev = dim
    layers.append(nn.Linear(prev, dims[-1], bias=False))
    return nn.Sequential(*layers)


class MMCR(Method):
    """MMCR: maximum manifold capacity representations :cite:`yerxa2023learning`.

    Architecture:
        - **Backbone**: any feature extractor producing a flat [B, D] embedding
        - **Projector**: MLP ``(Linear -> BN -> ReLU)* -> Linear``
        - **Loss**: :class:`~stable_pretraining.losses.MMCRLoss` on the
          sample-major ``[B, V, P]`` stack of projections

    :param encoder_name: timm model name (e.g. ``"vit_small_patch16_224"``,
        ``"resnet18"``) or a pre-instantiated ``nn.Module`` whose ``forward``
        returns a ``[B, D]`` tensor.
    :param projector_dims: Hidden + output dimensions of the projector
        (default ``(512, 128)``).
    :param lmbda: Nonnegative weight of the local (per-sample) nuclear norm;
        0 as in the authors' CIFAR entry point.
    :param eps: Positive L2-normalization denominator floor.
    :param gather_distributed: Use the global batch through a differentiable
        all-gather under DDP.
    :param low_resolution: Adapt first conv for 32x32 inputs (CIFAR-style).
    :param pretrained: Load pretrained timm weights for the encoder.

    Note:
        The default optimizer is AdamW (lr 1e-3, weight decay 1e-4) with the
        Module default scheduler; override it by assigning ``model.optim``.

    Example::

        model = MMCR(encoder_name="resnet18", low_resolution=True)
        out = model([v1, v2, v3])  # any number >= 2 of aligned views
        out.loss.backward()

        model.eval()
        features = model(v1).embedding  # single view: no loss
    """

    forward_fn = mmcr
    meta = META
    inputs = _two_views_or_list

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_dims: Sequence[int] = (512, 128),
        lmbda: float = 0.0,
        eps: float = 1e-12,
        gather_distributed: bool = True,
        low_resolution: bool = False,
        pretrained: bool = False,
    ) -> None:
        super().__init__()

        if isinstance(encoder_name, str):
            self.backbone = from_timm(
                encoder_name,
                num_classes=0,
                low_resolution=low_resolution,
                pretrained=pretrained,
            )
        else:
            self.backbone = encoder_name

        # Detect the embedding dimension; eval mode so BatchNorm statistics of
        # the encoder are not updated by the dummy input.
        was_training = self.backbone.training
        self.backbone.eval()
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 224, 224)
            self.embed_dim = self.backbone(dummy).shape[-1]
        self.backbone.train(was_training)

        self.projector = _build_projector(self.embed_dim, list(projector_dims))
        self.mmcr_loss = MMCRLoss(lmbda, eps, gather_distributed)
        self.optim = {"optimizer": {"type": "AdamW", "lr": 1e-3, "weight_decay": 1e-4}}
