"""MaskFeat: Masked feature prediction with HOG targets.

Replaces MAE's pixel reconstruction with the prediction of *Histograms of
Oriented Gradients* (HOG) at masked patch positions. HOG is a hand-crafted
feature with a strong inductive bias (scale + photometric invariance) that
keeps the encoder from learning low-level texture only.

References:
    Wei et al. "Masked Feature Prediction for Self-Supervised Visual
    Pre-Training." CVPR 2022. https://arxiv.org/abs/2112.09133
"""

from typing import Union

import torch
import torch.nn as nn

from stable_pretraining.methods._base import Method, MethodOutput, images

from .forward import maskfeat
from .meta import META

__all__ = ["MaskFeat", "MaskFeatOutput"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
MaskFeatOutput = MethodOutput


class MaskFeat(Method):
    """MaskFeat: predict per-patch HOG at masked positions :cite:`wei2022masked`.

    :param encoder_name: timm ViT name (default ``"vit_small_patch16_224"``).
    :param patch_size: Patch size (default 16, must match encoder).
    :param mask_ratio: Fraction of patches masked (default 0.4).
    :param n_hog_bins: HOG orientation bins (default 9).
    :param image_size: Input size (default 224).
    :param in_channels: Image channels (default 3).
    :param pretrained: Load pretrained timm weights.

    Example::

        model = MaskFeat("vit_small_patch16_224")
        images = torch.randn(8, 3, 224, 224)

        out = model(images)  # train mode: runs forward.maskfeat with stage "fit"
        out.loss.backward()

        model.eval()
        features = model(images).embedding  # [8, embed_dim]; out.loss is None
    """

    forward_fn = maskfeat
    meta = META
    inputs = images

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        patch_size: int = 16,
        mask_ratio: float = 0.4,
        n_hog_bins: int = 9,
        image_size: int = 224,
        in_channels: int = 3,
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
                torch.zeros(1, in_channels, image_size, image_size)
            )
        self.has_cls = (
            hasattr(self.encoder, "cls_token")
            and self.encoder.cls_token is not None
            and seq.shape[1] > 1
        )
        embed_dim = seq.shape[-1]
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.mask_ratio = mask_ratio
        self.n_hog_bins = n_hog_bins
        self.image_size = image_size
        self.in_channels = in_channels

        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.head = nn.Linear(embed_dim, in_channels * n_hog_bins)
