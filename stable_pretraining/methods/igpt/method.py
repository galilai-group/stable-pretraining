"""iGPT: Autoregressive image modelling.

This implementation follows the modern *AIM* lineage (Apple, 2024) — an
autoregressive ViT that predicts the next *patch* (not the next pixel) by
regressing pixel values with MSE. It keeps the iGPT spirit (left-to-right
transformer over an image sequence) while sidestepping the pixel-cluster
tokenization that the original 2020 iGPT paper depended on.

If you want the classical pixel-clustered iGPT, supply a custom tokenizer
that maps images to discrete pixel codes (analogous to BEiT's tokenizer).

References:
    Chen, Radford, et al. "Generative Pretraining from Pixels." ICML 2020.
        https://cdn.openai.com/papers/Generative_Pretraining_from_Pixels_V2.pdf
    El-Nouby et al. "Scalable Pre-training of Large Autoregressive Image
        Models." arXiv 2024. https://arxiv.org/abs/2401.08541
"""

from typing import Union

import torch
import torch.nn as nn

from stable_pretraining.methods._base import Method, MethodOutput, images

from .forward import igpt
from .meta import META

__all__ = ["iGPT", "iGPTOutput"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
iGPTOutput = MethodOutput


class iGPT(Method):
    """Autoregressive image GPT (AIM-style next-patch regression) :cite:`elnouby2024scalable`.

    A standard timm ViT encoder is used in causal mode: every patch can
    only attend to itself and earlier patches (raster order). At every
    position the model predicts the *next* patch's pixel values via a
    linear head and minimises MSE.

    :param encoder_name: timm ViT model name (default ``"vit_small_patch16_224"``).
    :param patch_size: Patch side length (default 16, must match encoder).
    :param image_size: Input size (default 224).
    :param in_channels: Image channels (default 3).
    :param pretrained: Load pretrained timm weights.

    Example::

        model = iGPT("vit_small_patch16_224")
        images = torch.randn(8, 3, 224, 224)

        out = model(images)  # train mode: runs forward.igpt with stage "fit"
        out.loss.backward()

        model.eval()
        features = model(images).embedding  # [8, embed_dim]; out.loss is None
    """

    forward_fn = igpt
    meta = META
    inputs = images

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        patch_size: int = 16,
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
        embed_dim = seq.shape[-1]
        self.has_cls = (
            hasattr(self.encoder, "cls_token")
            and self.encoder.cls_token is not None
            and seq.shape[1] > 1
        )
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.image_size = image_size
        self.in_channels = in_channels

        # Linear head: predict the next patch's pixel values.
        self.head = nn.Linear(embed_dim, in_channels * patch_size * patch_size)

        # Pre-build attention mask hooks: timm's attention is fused, so we set
        # the global ``attn_mask`` attribute on each block at forward time.
        self._mask_cache: dict = {}
