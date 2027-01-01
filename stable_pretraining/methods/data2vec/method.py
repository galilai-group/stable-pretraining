"""data2vec: Predicting contextualised representations.

Self-supervised learning by having a student predict the EMA-teacher's
contextualised representation (top-K block average of patch tokens) at
masked positions. No augmentations, no negatives, modality-agnostic.

References:
    Baevski et al. "data2vec: A General Framework for Self-supervised
    Learning in Speech, Vision and Language." ICML 2022.
    https://arxiv.org/abs/2202.03555
"""

from typing import Union

import torch
import torch.nn as nn

from stable_pretraining.backbone import TeacherStudentWrapper
from stable_pretraining.methods._base import Method, MethodOutput, images

from .forward import data2vec
from .meta import META

__all__ = ["Data2Vec", "Data2VecOutput"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
Data2VecOutput = MethodOutput


class Data2Vec(Method):
    """data2vec for vision :cite:`baevski2022data2vec`: predict EMA-teacher block-averaged features.

    :param encoder_name: timm ViT name (default ``"vit_small_patch16_224"``).
    :param top_k_blocks: Number of top transformer blocks averaged on the
        teacher side to form the prediction target (default 6).
    :param mask_ratio: Fraction of patch tokens masked on the student input
        (default 0.6). Masked tokens are replaced by a learnable token before
        the encoder.
    :param ema_decay_start: Initial teacher EMA (default 0.999).
    :param ema_decay_end: Final teacher EMA (default 0.9999).
    :param image_size: Input size (default 224).
    :param pretrained: Load pretrained timm weights.

    Example::

        model = Data2Vec("vit_small_patch16_224")
        images = torch.randn(8, 3, 224, 224)

        out = model(images)  # train mode: runs forward.data2vec with stage "fit"
        out.loss.backward()

        model.eval()
        features = model(images).embedding  # [8, embed_dim]; out.loss is None
    """

    forward_fn = data2vec
    meta = META
    inputs = images

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        top_k_blocks: int = 6,
        mask_ratio: float = 0.6,
        ema_decay_start: float = 0.999,
        ema_decay_end: float = 0.9999,
        image_size: int = 224,
        pretrained: bool = False,
    ):
        super().__init__()

        if isinstance(encoder_name, str):
            import timm

            base = timm.create_model(encoder_name, num_classes=0, pretrained=pretrained)
        else:
            base = encoder_name

        with torch.no_grad():
            embed_dim = base(torch.zeros(1, 3, image_size, image_size)).shape[-1]
        self.embed_dim = embed_dim
        self.top_k_blocks = top_k_blocks
        self.mask_ratio = mask_ratio
        self.image_size = image_size

        self.encoder = TeacherStudentWrapper(
            base,
            warm_init=True,
            base_ema_coefficient=ema_decay_start,
            final_ema_coefficient=ema_decay_end,
        )

        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        # Linear regression head that maps encoded features to the target dim
        self.regressor = nn.Linear(embed_dim, embed_dim)
