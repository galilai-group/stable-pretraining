"""VICRegL: VICReg + local feature matching.

Adds a local term to VICReg by matching the *most similar* spatial
location across two views (or by L2-distance on coordinate maps). The
global term is the same as VICReg (variance / invariance / covariance);
the local term applies the same VICReg objective on patch tokens after a
nearest-neighbour assignment.

References:
    Bardes, Ponce, LeCun. "VICRegL: Self-Supervised Learning of Local
    Visual Features." NeurIPS 2022. https://arxiv.org/abs/2210.01571
"""

from typing import Union

import torch
import torch.nn as nn

from stable_pretraining.losses import VICRegLoss
from stable_pretraining.methods._base import Method, MethodOutput

from .forward import vicregl
from .meta import META

__all__ = ["VICRegL", "VICRegLOutput"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
VICRegLOutput = MethodOutput


def _projector(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.BatchNorm1d(hidden_dim),
        nn.ReLU(inplace=True),
        nn.Linear(hidden_dim, hidden_dim),
        nn.BatchNorm1d(hidden_dim),
        nn.ReLU(inplace=True),
        nn.Linear(hidden_dim, out_dim, bias=False),
    )


class VICRegL(Method):
    """VICRegL: VICReg with an extra local-feature term :cite:`bardes2022vicregl`.

    :param encoder_name: timm ViT name (default ``"vit_small_patch16_224"``).
    :param projector_dim: Output dim of both global and local projectors
        (default 2048).
    :param sim_coeff: Invariance weight (default 25.0).
    :param std_coeff: Variance weight (default 25.0).
    :param cov_coeff: Covariance weight (default 1.0).
    :param alpha: Mixing weight between global and local terms (default 0.75
        means global gets 75%).
    :param image_size: Input size (default 224).
    :param pretrained: Load pretrained timm weights.

    Example::

        model = VICRegL(encoder_name="vit_small_patch16_224")

        v1 = torch.randn(64, 3, 224, 224)
        v2 = torch.randn(64, 3, 224, 224)
        out = model(v1, v2)  # train mode: runs forward.vicregl with stage "fit"
        out.loss.backward()

        # eval: single view, CLS embedding only (out.loss is None)
        model.eval()
        out = model(v1)
        features = out.embedding  # [64, embed_dim]
    """

    forward_fn = vicregl
    meta = META

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_dim: int = 2048,
        sim_coeff: float = 25.0,
        std_coeff: float = 25.0,
        cov_coeff: float = 1.0,
        alpha: float = 0.75,
        image_size: int = 224,
        pretrained: bool = False,
    ):
        super().__init__()

        if isinstance(encoder_name, str):
            import timm

            self.encoder = timm.create_model(
                encoder_name, num_classes=0, pretrained=pretrained
            )
        else:
            self.encoder = encoder_name

        with torch.no_grad():
            seq = self.encoder.forward_features(
                torch.zeros(1, 3, image_size, image_size)
            )
        embed_dim = seq.shape[-1]
        self.embed_dim = embed_dim
        self.alpha = alpha

        self.projector_global = _projector(embed_dim, projector_dim, projector_dim)
        self.projector_local = _projector(embed_dim, projector_dim, projector_dim)
        self.vicreg_loss = VICRegLoss(
            sim_coeff=sim_coeff, std_coeff=std_coeff, cov_coeff=cov_coeff
        )
