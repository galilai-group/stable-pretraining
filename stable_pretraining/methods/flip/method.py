"""FLIP: fast language-image pre-training through image-token masking.

References:
    Li et al. "Scaling Language-Image Pre-training via Masking." CVPR 2023.
    https://arxiv.org/abs/2212.00794

Example::

    import stable_pretraining as spt

    model = spt.FLIP(text_encoder=text_encoder, text_dim=512, mask_ratio=0.5)
    out = model(images, input_ids)
    out.loss.backward()

See ``benchmarks/coco/flip.py`` for the COCO training and retrieval benchmark.
"""

import math
from typing import Optional, Union

import torch
from torch import nn

from stable_pretraining.backbone import MaskedEncoder, PatchMasking
from stable_pretraining.losses import CLIPLoss
from stable_pretraining.methods._base import Method, MethodOutput, trains_when

from .forward import _flip_image, _flip_text, flip
from .meta import META

__all__ = ["FLIP", "FLIPOutput"]


#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
FLIPOutput = MethodOutput


@trains_when(
    lambda images=None, input_ids=None, attention_mask=None: (
        images is not None and input_ids is not None
    )
)
def _image_text(
    images: Optional[torch.Tensor] = None,
    input_ids: Optional[torch.Tensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
) -> dict:
    """Pack images and/or tokenized captions into FLIP's batch dict."""
    batch = {}
    if images is not None:
        batch["image"] = images
    if input_ids is not None:
        batch["input_ids"] = input_ids
    if attention_mask is not None:
        batch["attention_mask"] = attention_mask
    return batch


class FLIP(Method):
    """Train paired image and text encoders with FLIP :cite:`li2023scaling`.

    The image encoder processes randomly selected patches in training mode and
    all patches in evaluation mode. Its output tokens, including CLS, are
    averaged before a linear projection. Text encoding and tokenization are
    independent of FLIP: supply an encoder returning one pooled feature vector
    per caption.

    :param encoder_name: Standard timm ViT name or prebuilt timm ViT with
        absolute positional embeddings. A supplied model's classifier is removed.
    :param text_encoder: Module accepting ``input_ids`` and, when provided,
        ``attention_mask`` as keyword arguments; returns a ``[B, text_dim]``
        tensor. Keyword-only and required.
    :param text_dim: Width of the text encoder's pooled features. Keyword-only
        and required.
    :param projector_dim: Shared image/text embedding width (linear heads).
    :param mask_ratio: Fraction of image patches removed during training, in
        ``[0, 1)``. Zero supports unmasked training with gradients enabled.
    :param temperature: Initial contrastive temperature, in ``[0.01, 1]``.
    :param pretrained: Load pretrained image weights when using a model name.

    Note:
        Masking follows module mode: use ``model.eval()`` for full-image
        retrieval. Distributed training requires equal local batch sizes and
        paired rows in the same order on both modalities.

    Example::

        model = FLIP(text_encoder=text_encoder, text_dim=512)
        model.optim = {"optimizer": {"type": "AdamW", "lr": 3e-4}}
        out = model(images, input_ids)  # runs forward.flip with stage "fit"
        out.loss.backward()  # out.image_embedding / out.text_embedding: projections
        out = model(batch, stage="fit")  # dict, as spt.Manager calls it
        model.eval()
        features = model(images).embedding  # unmasked, no loss
    """

    forward_fn = flip
    meta = META
    inputs = _image_text

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        *,
        text_encoder: nn.Module,
        text_dim: int,
        projector_dim: int = 512,
        mask_ratio: float = 0.5,
        temperature: float = 0.07,
        pretrained: bool = False,
    ) -> None:
        if text_encoder is None or text_dim is None:
            raise ValueError("FLIP requires a text_encoder and its text_dim")
        if text_dim <= 0 or projector_dim <= 0:
            raise ValueError("text_dim and projector_dim must be positive")
        if not 0.01 <= temperature <= 1.0:
            raise ValueError("temperature must be in [0.01, 1]")
        masking = PatchMasking(mask_ratio=mask_ratio)
        super().__init__()
        self.image_encoder = MaskedEncoder(
            encoder_name, masking=masking, pretrained=pretrained
        )
        self.embed_dim = self.image_encoder.embed_dim
        self.text_encoder = text_encoder
        self.image_projector = nn.Linear(self.embed_dim, projector_dim, bias=False)
        self.text_projector = nn.Linear(text_dim, projector_dim, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / temperature)))
        self.clip_loss = CLIPLoss()
        self.save_hyperparameters(
            dict(
                text_dim=text_dim,
                projector_dim=projector_dim,
                mask_ratio=mask_ratio,
                temperature=temperature,
                pretrained=pretrained,
            )
        )
        if isinstance(encoder_name, str):
            self.save_hyperparameters({"encoder_name": encoder_name})

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """Return normalized projected image features, preserving gradient mode.

        :param images: Images of shape ``[B, C, H, W]``. Masking follows the
            encoder's train/eval mode, just as in the paired forward pass.
        :return: Image embeddings of shape ``[B, projector_dim]``.
        """
        return _flip_image(self, images)[1]

    def encode_text(
        self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Return normalized projected text features, preserving gradient mode.

        :param input_ids: Token IDs of shape ``[B, L]``.
        :param attention_mask: Optional padding mask forwarded to the text encoder.
        :return: Text embeddings of shape ``[B, projector_dim]``.
        """
        return _flip_text(self, input_ids, attention_mask)
