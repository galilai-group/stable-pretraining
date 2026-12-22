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
from dataclasses import dataclass
from typing import Optional, Union

import torch
from torch import nn
from transformers.utils import ModelOutput

from stable_pretraining import Module
from stable_pretraining.backbone import MaskedEncoder, PatchMasking
from stable_pretraining.forward import _flip_image, _flip_loss, _flip_text
from stable_pretraining.forward import flip as flip_forward
from stable_pretraining.losses import CLIPLoss


@dataclass
class FLIPOutput(ModelOutput):
    """Output from the FLIP forward pass.

    :ivar loss: Symmetric image-text contrastive loss (0 without text)
    :ivar embedding: Pooled pre-projection image features [B, D]
    :ivar projection: Normalized projected image features [B, P]
    :ivar text_projection: Normalized projected text features [B, P]
        (None without text)
    """

    loss: torch.Tensor = None
    embedding: torch.Tensor = None
    projection: Optional[torch.Tensor] = None
    text_projection: Optional[torch.Tensor] = None


class FLIP(Module):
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
        out = model(images, input_ids)  # FLIPOutput with loss
        out = model(batch, stage="fit")  # dict, as spt.Manager calls it
        model.eval()
        features = model(images).embedding  # unmasked, no loss
    """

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

    def forward(
        self,
        images: Union[torch.Tensor, dict],
        input_ids: Optional[Union[torch.Tensor, str]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        stage: Optional[str] = None,
    ) -> Union[FLIPOutput, dict]:
        """Run FLIP on paired images and captions, or on a batch dict with a stage.

        Called as ``model(batch, stage="fit")`` (or ``model(batch, "fit")``,
        as :class:`~stable_pretraining.callbacks.OnlineProbe` calls it), the way
        :class:`~stable_pretraining.Module` training and validation steps call
        it, it runs :func:`~stable_pretraining.forward.flip` on the batch dict
        and returns its output dict, so the class trains with
        :class:`~stable_pretraining.Manager`. Called on tensors, it returns a
        :class:`FLIPOutput`; with ``input_ids=None`` it only embeds the images
        and the loss is zero.

        :param images: Images ``[B, C, H, W]`` or a batch dict.
        :param input_ids: Token IDs ``[B, L]`` paired row-wise with ``images``.
        :param attention_mask: Optional padding mask for the text encoder.
        :param stage: Lightning stage; required with a batch dict, by keyword or
            as the second positional argument.
        :return: :class:`FLIPOutput`, or the forward-function dict for a batch.
        """
        if isinstance(images, dict):
            # Module steps pass the stage by keyword; OnlineProbe passes it
            # positionally, i.e. in the ``input_ids`` slot.
            if stage is None and isinstance(input_ids, str):
                stage = input_ids
            if stage is None:
                raise ValueError(
                    "A batch dict needs a stage, e.g. model(batch, stage='fit')."
                )
            return flip_forward(self, images, stage)

        embedding, projection = _flip_image(self, images)
        if input_ids is None:
            return FLIPOutput(
                loss=torch.zeros((), device=embedding.device, dtype=embedding.dtype),
                embedding=embedding,
                projection=projection,
                text_projection=None,
            )
        if images.shape[0] != input_ids.shape[0]:
            raise ValueError("FLIP requires equal image and text batch sizes")
        text_projection = _flip_text(self, input_ids, attention_mask)
        return FLIPOutput(
            loss=_flip_loss(self, projection, text_projection),
            embedding=embedding,
            projection=projection,
            text_projection=text_projection,
        )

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
