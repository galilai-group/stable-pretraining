"""SigLIP: Sigmoid Loss for Language-Image Pre-training.

Image-text pretraining where every image-text pair in the batch is scored as
an independent binary classification (match / no match) with a sigmoid loss,
instead of CLIP's batch-wide softmax.

References:
    Zhai et al. "Sigmoid Loss for Language Image Pre-Training." ICCV 2023.
    https://arxiv.org/abs/2303.15343

Example::

    from stable_pretraining.methods import SigLIP

    model = SigLIP()  # random-init ViT-B/16 image + text towers

    images = torch.randn(8, 3, 224, 224)
    input_ids = torch.randint(0, 32000, (8, 64))
    out = model(images=images, input_ids=input_ids)
    out.loss.backward()

    # training with spt.Manager: batches are dicts with "image" and
    # "tokenized_prompt" (optionally "attention_mask")
    state = model(batch, stage="fit")  # runs stable_pretraining.forward.siglip
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from stable_pretraining.losses import SigLIPLoss
from stable_pretraining.methods._base import Method, MethodOutput

from .forward import _pooled_embedding, siglip
from .meta import META

__all__ = ["SigLIP", "SigLIPOutput"]


#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
SigLIPOutput = MethodOutput


def _image_text(
    images: Optional[torch.Tensor] = None,
    input_ids: Optional[torch.Tensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
) -> dict:
    """Pack images and/or token ids into SigLIP's batch dict."""
    batch = {}
    if images is not None:
        batch["image"] = images
    if input_ids is not None:
        batch["tokenized_prompt"] = input_ids
    if attention_mask is not None:
        batch["attention_mask"] = attention_mask
    return batch


def _build_siglip_towers(model_name: Optional[str], pretrained: bool):
    """Return (vision_model, text_model, logit_scale, logit_bias) from Hugging Face.

    ``logit_scale`` / ``logit_bias`` are the checkpoint's learned values when
    ``pretrained`` is True, else ``None``.
    """
    from transformers import SiglipConfig, SiglipModel

    if pretrained:
        if model_name is None:
            raise ValueError("pretrained=True requires a model_name.")
        model = SiglipModel.from_pretrained(model_name)
        return (
            model.vision_model,
            model.text_model,
            float(model.logit_scale.detach().reshape(())),
            float(model.logit_bias.detach().reshape(())),
        )

    config = SiglipConfig.from_pretrained(model_name) if model_name else SiglipConfig()
    model = SiglipModel(config)
    return model.vision_model, model.text_model, None, None


class SigLIP(Method):
    """SigLIP: image-text pretraining with a pairwise sigmoid loss :cite:`zhai2023sigmoid`.

    Architecture:
        - **Vision tower**: image encoder producing a pooled [B, D] embedding
        - **Text tower**: text encoder producing a pooled [B, D] embedding
        - **Loss**: :class:`~stable_pretraining.losses.SigLIPLoss` with a
          learnable logit scale and bias

    :param model_name: Hugging Face SigLIP checkpoint (e.g.
        ``"google/siglip-base-patch16-224"``). With ``pretrained=False`` only
        its config is used (random init). If ``None``, uses the default
        ``SiglipConfig`` (ViT-B/16 at 224px, 64-token text), which needs no
        download.
    :param pretrained: Load the checkpoint's weights, including its learned
        logit scale and bias.
    :param vision_encoder: Custom image encoder. Must be passed together with
        ``text_encoder``; overrides ``model_name``. Called as
        ``vision_encoder(images)``.
    :param text_encoder: Custom text encoder, called as
        ``text_encoder(input_ids, attention_mask=...)``.
    :param init_logit_scale: Initial log-space logit scale (ignored when the
        values come from a pretrained checkpoint). Paper default ``log(10)``.
    :param init_logit_bias: Initial logit bias (ignored when loaded from a
        pretrained checkpoint). Paper default ``-10``.
    :param gather_distributed: Use negatives from all ranks under DDP.

    Example::

        model = SigLIP(model_name="google/siglip-base-patch16-224", pretrained=True)

        out = model(images=images, input_ids=input_ids)  # runs forward.siglip
        out.loss.backward()

        # eval: embed one modality, no loss
        model.eval()
        image_embeds = model(images=images).image_embeds
    """

    forward_fn = siglip
    meta = META
    inputs = _image_text

    def __init__(
        self,
        model_name: Optional[str] = None,
        pretrained: bool = False,
        vision_encoder: Optional[nn.Module] = None,
        text_encoder: Optional[nn.Module] = None,
        init_logit_scale: float = math.log(10.0),
        init_logit_bias: float = -10.0,
        gather_distributed: bool = True,
    ):
        super().__init__()

        if (vision_encoder is None) != (text_encoder is None):
            raise ValueError("Pass both vision_encoder and text_encoder, or neither.")
        if pretrained and vision_encoder is not None:
            raise ValueError(
                "pretrained=True loads Hugging Face towers; it cannot be combined "
                "with custom vision_encoder/text_encoder."
            )

        if vision_encoder is not None:
            self.vision_model = vision_encoder
            self.text_model = text_encoder
        else:
            vision, text, scale, bias = _build_siglip_towers(model_name, pretrained)
            self.vision_model = vision
            self.text_model = text
            if scale is not None:
                init_logit_scale, init_logit_bias = scale, bias

        # Embeddings are normalized in forward(), so the loss skips it.
        self.siglip_loss = SigLIPLoss(
            init_logit_scale=init_logit_scale,
            init_logit_bias=init_logit_bias,
            normalize=False,
            gather_distributed=gather_distributed,
        )

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """L2-normalized image embeddings [B, D]."""
        return F.normalize(
            _pooled_embedding(self.vision_model(images), "image_embeds"), dim=-1
        )

    def encode_text(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """L2-normalized text embeddings [B, D]."""
        kwargs = {} if attention_mask is None else {"attention_mask": attention_mask}
        outputs = self.text_model(input_ids, **kwargs)
        return F.normalize(_pooled_embedding(outputs, "text_embeds"), dim=-1)
