"""SFRIK: Self-supervised learning with rotation-invariant kernels.

Two augmented views are L2-normalised on the unit sphere and trained with a
view-agreement MSE plus a kernel MMD penalty that pushes each view's
distribution towards the uniform distribution on the sphere. The kernel is a
weighted sum of the first three Legendre (Gegenbauer) polynomials, so its mean
under the uniform target is zero and no target samples are needed.

References:
    Zheng, Puy, Riccietti, Pérez, Gribonval.
    "Self-supervised learning with rotation-invariant kernels." ICLR 2023.
    https://arxiv.org/abs/2208.00789

Example::

    from stable_pretraining.methods import SFRIK
    import lightning as pl

    model = SFRIK(encoder_name="resnet18", low_resolution=True)

    trainer = pl.Trainer(max_epochs=400)
    trainer.fit(model, dataloader)
"""

from typing import Sequence, Union

import torch
import torch.nn as nn

from stable_pretraining.backbone import from_timm
from stable_pretraining.methods._base import Method, MethodOutput

from .forward import sfrik
from .loss import SFRIKLoss
from .meta import META

__all__ = ["SFRIK", "SFRIKOutput"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
SFRIKOutput = MethodOutput


def _build_sfrik_projector(in_dim: int, hidden_dims: Sequence[int]) -> nn.Module:
    """Linear-BN-ReLU hidden layers ending in a bias-free Linear.

    This is the reference SFRIK projector (inherited from VICReg); the
    small-dataset recipe uses ``(8192, 8192, 8192)``.
    """
    if len(hidden_dims) < 1:
        raise ValueError("hidden_dims must contain at least one entry")
    layers = []
    prev = in_dim
    for i, dim in enumerate(hidden_dims):
        is_last = i == len(hidden_dims) - 1
        if is_last:
            layers.append(nn.Linear(prev, dim, bias=False))
        else:
            layers.append(nn.Linear(prev, dim))
            layers.append(nn.BatchNorm1d(dim))
            layers.append(nn.ReLU(inplace=True))
        prev = dim
    return nn.Sequential(*layers)


class SFRIK(Method):
    """SFRIK: two-view self-supervised learning with rotation-invariant kernels :cite:`zheng2023sfrik`.

    Architecture:
        - **Backbone**: any feature extractor producing a flat [B, D] embedding
        - **Projector**: Linear-BN-ReLU MLP ending in a bias-free Linear
        - **Loss**: :class:`~stable_pretraining.losses.SFRIKLoss` (normalised
          MSE + degree-three spherical kernel MMD, gathered across ranks)

    :param encoder_name: timm model name (e.g. ``"resnet18"``) or a
        pre-instantiated ``nn.Module`` whose ``forward`` returns ``[B, D]``.
    :param projector_dims: Hidden + output dims of the projector. The default
        ``(8192, 8192, 8192)`` is the reference small-dataset recipe; the
        ImageNet recipe uses ``(8192, 8192, 32768)`` with ``sim_coeff=40000``.
    :param sim_coeff: View-agreement (MSE) weight (default 4000.0). The MSE
        averages over feature dimensions, so retune it with the output width.
    :param mmd_coeff: Kernel uniformity weight (default 1.0).
    :param kernel_weights: Weights of the degree 1, 2 and 3 polynomials
        (default ``(1.0, 40.0, 40.0)``).
    :param low_resolution: Adapt first conv for 32x32 inputs (CIFAR-style).
    :param pretrained: Load pretrained timm weights for the encoder.

    Example::

        model = SFRIK(encoder_name="resnet18", low_resolution=True)

        v1 = torch.randn(64, 3, 32, 32)
        v2 = torch.randn(64, 3, 32, 32)
        out = model(v1, v2)
        out.loss.backward()

        # eval: single view, no loss
        model.eval()
        features = model(v1).embedding

        # training with Manager: the batch-dict call runs forward.sfrik
        model.optim = {"optimizer": {"type": "AdamW", "lr": 1e-3}}
        spt.Manager(trainer=trainer, module=model, data=data)()
    """

    forward_fn = sfrik
    meta = META

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_dims: Sequence[int] = (8192, 8192, 8192),
        sim_coeff: float = 4000.0,
        mmd_coeff: float = 1.0,
        kernel_weights: Sequence[float] = (1.0, 40.0, 40.0),
        low_resolution: bool = False,
        pretrained: bool = False,
    ):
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

        with torch.no_grad():
            embed_dim = self.backbone(torch.zeros(1, 3, 224, 224)).shape[-1]
        self.embed_dim = embed_dim

        self.projector = _build_sfrik_projector(embed_dim, list(projector_dims))
        self.sfrik_loss = SFRIKLoss(
            sim_coeff=sim_coeff, mmd_coeff=mmd_coeff, kernel_weights=kernel_weights
        )
