"""CorInfoMax: self-supervised learning with a covariance log-determinant.

Reference: Ozsoy et al., https://arxiv.org/abs/2209.07999.

Example::

    import stable_pretraining as spt

    model = spt.CorInfoMax(encoder_name="resnet50", projector_dims=(2048, 128))
"""

from typing import Sequence

import torch
from torch import nn

from stable_pretraining.backbone import from_timm
from stable_pretraining.methods._base import Method, MethodOutput

from .forward import corinfomax
from .loss import CorInfoMaxLoss
from .meta import META

__all__ = ["CorInfoMax", "CorInfoMaxOutput"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
CorInfoMaxOutput = MethodOutput


class CorInfoMax(Method):
    """Configurable encoder/projector with the CorInfoMax objective :cite:`ozsoy2022corinfomax`.

    Args:
        encoder_name: timm model name or module returning ``[N, embed_dim]``.
        projector_dims: Hidden and output widths; hidden layers use ReLU, no BN.
        embed_dim: Encoder output width. Defaults to encoder ``num_features``;
            required for custom encoders without this metadata.
        sim_coeff: Weight of the MSE agreement term.
        cov_coeff: Weight of the covariance log-determinant term.
        mean_momentum: Previous-mean weight, in ``[0, 1)``.
        covariance_momentum: Previous-covariance weight, in ``[0, 1)``.
        initial_covariance: Initial covariance diagonal.
        epsilon: Diagonal regularizer inside each log-determinant.
        normalize: Normalize projections inside the loss.
        statistics_dtype: Precision of persistent mean/covariance buffers
            (defaults to ``torch.float64``; use ``torch.float32`` on MPS).
        low_resolution: Request a low-resolution stem for a named encoder.
        pretrained: Request pretrained weights for a named encoder.

    Note:
        The default optimizer is ``{"optimizer": "AdamW"}``; override it with
        ``model.optim = {...}`` after construction (``None`` disables it).
        Dataset transforms and class counts are external to the method. Custom
        spatial or token encoders need an adapter returning flat feature vectors.
        See ``benchmarks/cifar10/corinfomax-resnet18.py`` for the CIFAR benchmark.
    """

    forward_fn = corinfomax
    meta = META

    def __init__(
        self,
        encoder_name: str | nn.Module = "vit_small_patch16_224",
        projector_dims: Sequence[int] = (2048, 2048, 64),
        *,
        embed_dim: int | None = None,
        sim_coeff: float = 250.0,
        cov_coeff: float = 1.0,
        mean_momentum: float = 0.01,
        covariance_momentum: float = 0.01,
        initial_covariance: float = 1.0,
        epsilon: float = 1e-8,
        normalize: bool = True,
        statistics_dtype: torch.dtype = torch.float64,
        low_resolution: bool = False,
        pretrained: bool = False,
    ) -> None:
        backbone = (
            from_timm(
                encoder_name,
                num_classes=0,
                low_resolution=low_resolution,
                pretrained=pretrained,
            )
            if isinstance(encoder_name, str)
            else encoder_name
        )
        if not isinstance(backbone, nn.Module):
            raise TypeError("encoder_name must be a timm name or torch.nn.Module")
        if embed_dim is None:
            embed_dim = getattr(backbone, "num_features", None)
        if not isinstance(embed_dim, int) or embed_dim < 1:
            raise ValueError(
                "Provide a positive embed_dim for encoders without num_features"
            )
        dims = tuple(projector_dims)
        if not dims or any(not isinstance(dim, int) or dim < 1 for dim in dims):
            raise ValueError("projector_dims must contain positive integer widths")
        layers = []
        previous = embed_dim
        for index, width in enumerate(dims):
            final = index == len(dims) - 1
            layers.append(nn.Linear(previous, width, bias=not final))
            if not final:
                layers.append(nn.ReLU())
            previous = width
        loss_kwargs = dict(
            sim_coeff=sim_coeff,
            cov_coeff=cov_coeff,
            mean_momentum=mean_momentum,
            covariance_momentum=covariance_momentum,
            initial_covariance=initial_covariance,
            epsilon=epsilon,
            normalize=normalize,
            statistics_dtype=statistics_dtype,
        )
        super().__init__(
            backbone=backbone,
            projector=nn.Sequential(*layers),
            corinfomax_loss=CorInfoMaxLoss(dims[-1], **loss_kwargs),
            hparams={
                "method": "CorInfoMax",
                "encoder_name": (
                    encoder_name
                    if isinstance(encoder_name, str)
                    else type(backbone).__name__
                ),
                "embed_dim": embed_dim,
                "projector_dims": dims,
                "low_resolution": low_resolution,
                "pretrained": pretrained,
                **{
                    key: value
                    for key, value in loss_kwargs.items()
                    if key != "statistics_dtype"
                },
                "statistics_dtype": str(statistics_dtype),
            },
        )
        self.embed_dim = embed_dim
        self.optim = {"optimizer": "AdamW"}
