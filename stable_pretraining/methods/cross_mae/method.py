"""CrossMAE: Rethinking Patch Dependence for Masked Autoencoders.

CrossMAE keeps the MAE encoder path intact but replaces the joint
self-attention decoder with a cross-attention decoder. Mask tokens query the
visible encoder tokens, so reconstruction cost scales with the number of
predicted masked patches rather than the full patch sequence.

References:
    Fu et al. "Rethinking Patch Dependence for Masked Autoencoders." TMLR 2025.
    https://arxiv.org/abs/2401.14391
"""

from typing import Sequence, Union

import torch.nn as nn

from stable_pretraining.methods._base import Method, MethodOutput, images

from .forward import cross_mae
from .meta import META
from .modules import CrossMAEDecoder

__all__ = ["CrossMAE", "CrossMAEOutput"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
CrossMAEOutput = MethodOutput


class CrossMAE(Method):
    """CrossMAE masked autoencoding with a cross-attention decoder :cite:`fu2025rethinking`.

    :param encoder_name: timm ViT name or pre-built ViT-like ``nn.Module``.
    :param decoder_embed_dim: Decoder hidden dimension.
    :param decoder_depth: Number of cross-attention decoder blocks.
    :param decoder_num_heads: Decoder attention heads.
    :param mask_ratio: Fraction of patches hidden from the encoder.
    :param kept_mask_ratio: Fraction of all patches reconstructed by the decoder.
    :param norm_pix_loss: Normalize target pixels per patch.
    :param weight_feature_maps: Mix selected encoder feature maps per decoder layer.
    :param use_feature_maps: Encoder block indices to mix. ``(-1,)`` means all blocks.
    :param use_input: Include the encoder input tokens in the feature-map mixer.
    :param self_attn: Add self-attention among decoder mask queries before cross-attn.
    :param mlp_ratio: MLP expansion ratio in decoder blocks.
    :param image_size: Input image size used to configure patch positions.
    :param in_channels: Number of image channels.
    :param pretrained: Load pretrained timm encoder weights.

    Example::

        model = CrossMAE("vit_small_patch16_224", mask_ratio=0.75)
        images = torch.randn(8, 3, 224, 224)

        out = model(images)  # train mode: runs forward.cross_mae with stage "fit"
        out.loss.backward()

        model.eval()
        features = model(images).embedding  # [8, embed_dim]; out.loss is None
    """

    forward_fn = cross_mae
    meta = META
    inputs = images

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        decoder_embed_dim: int = 256,
        decoder_depth: int = 12,
        decoder_num_heads: int = 8,
        mask_ratio: float = 0.75,
        kept_mask_ratio: float = 0.75,
        norm_pix_loss: bool = True,
        weight_feature_maps: bool = True,
        use_feature_maps: Sequence[int] = (-1,),
        use_input: bool = True,
        self_attn: bool = False,
        mlp_ratio: float = 4.0,
        image_size: int = 224,
        in_channels: int = 3,
        pretrained: bool = False,
    ):
        super().__init__()
        if not 0.0 < kept_mask_ratio <= mask_ratio < 1.0:
            raise ValueError(
                "kept_mask_ratio and mask_ratio must satisfy "
                f"0 < kept_mask_ratio <= mask_ratio < 1, got "
                f"{kept_mask_ratio=} and {mask_ratio=}"
            )

        if isinstance(encoder_name, str):
            import timm

            self.encoder = timm.create_model(
                encoder_name,
                num_classes=0,
                pretrained=pretrained,
            )
        else:
            self.encoder = encoder_name

        patch_embed = self.encoder.patch_embed
        patch_size = patch_embed.patch_size
        patch_size = patch_size[0] if isinstance(patch_size, tuple) else patch_size
        grid_size = patch_embed.grid_size
        grid_size = (grid_size, grid_size) if isinstance(grid_size, int) else grid_size
        num_patches = grid_size[0] * grid_size[1]
        embed_dim = self.encoder.embed_dim
        blocks = self.encoder.blocks

        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.mask_ratio = mask_ratio
        self.kept_mask_ratio = kept_mask_ratio
        self.norm_pix_loss = norm_pix_loss
        self.image_size = image_size
        self.in_channels = in_channels
        self.has_cls = (
            hasattr(self.encoder, "cls_token") and self.encoder.cls_token is not None
        )
        self.use_feature_maps = self._resolve_feature_maps(
            use_feature_maps, len(blocks)
        )
        self.use_input = use_input
        num_feature_maps = len(self.use_feature_maps) + int(use_input)

        self.decoder = CrossMAEDecoder(
            encoder_dim=embed_dim,
            decoder_dim=decoder_embed_dim,
            output_dim=in_channels * patch_size * patch_size,
            num_patches=num_patches,
            grid_size=grid_size,
            depth=decoder_depth,
            num_heads=decoder_num_heads,
            mlp_ratio=mlp_ratio,
            self_attn=self_attn,
            weight_feature_maps=weight_feature_maps,
            num_feature_maps=num_feature_maps,
        )

    @staticmethod
    def _resolve_feature_maps(indices: Sequence[int], depth: int) -> list[int]:
        indices = list(indices)
        if indices == [-1]:
            return list(range(depth))
        return [idx if idx >= 0 else depth + idx for idx in indices]
