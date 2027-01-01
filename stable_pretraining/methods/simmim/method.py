"""SimMIM: Simple Framework for Masked Image Modeling.

Predicts raw pixel values for masked patches via a 1-layer linear decoder.
Unlike MAE, SimMIM passes both visible and mask tokens through the encoder
and uses a trivial decoder, making it cleaner to integrate with any ViT.

References:
    Xie et al. "SimMIM: A Simple Framework for Masked Image Modeling."
    CVPR 2022. https://arxiv.org/abs/2111.09886
"""

from typing import Union

import torch
import torch.nn as nn

from stable_pretraining.methods._base import Method, MethodOutput, images

from .forward import simmim
from .meta import META

__all__ = ["SimMIM", "SimMIMOutput"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
SimMIMOutput = MethodOutput


class SimMIM(Method):
    """SimMIM masked image modeling :cite:`xie2022simmim`.

    :param encoder_name: timm model name (default ``"vit_small_patch16_224"``).
    :param patch_size: Patch size (must match the encoder's).
    :param mask_ratio: Fraction of patches to mask (default 0.6, paper used 0.6).
    :param in_channels: Image channels (default 3).
    :param image_size: Input image size (default 224).
    :param pretrained: Load pretrained timm weights.

    Example::

        model = SimMIM("vit_small_patch16_224")
        images = torch.randn(8, 3, 224, 224)

        out = model(images)  # train mode: runs forward.simmim with stage "fit"
        out.loss.backward()

        model.eval()
        features = model(images).embedding  # [8, embed_dim]; out.loss is None
    """

    forward_fn = simmim
    meta = META
    inputs = images

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        patch_size: int = 16,
        mask_ratio: float = 0.6,
        in_channels: int = 3,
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
            embed_dim = self.encoder(
                torch.zeros(1, in_channels, image_size, image_size)
            ).shape[-1]
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.mask_ratio = mask_ratio
        self.in_channels = in_channels
        self.image_size = image_size

        # Learnable mask token (same dim as patch embedding input space)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        # 1-layer linear decoder: embed_dim -> per-patch pixels
        self.decoder = nn.Linear(embed_dim, patch_size * patch_size * in_channels)
