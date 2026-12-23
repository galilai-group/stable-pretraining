"""LeVLJEPA: End-to-End Vision-Language Pretraining Without Negatives.

Kuhn et al., 2026. https://arxiv.org/abs/2607.00784

Example::

    import stable_pretraining as spt

    model = spt.methods.LeVLJEPA(
        vision_encoder, text_encoder, vision_dim=768, text_dim=512
    )
    out = model(images, input_ids, attention_mask)
    out.loss.backward()
"""

from .forward import levljepa
from .loss import LeVLJEPALoss
from .method import LeVLJEPA

from .method import _head  # noqa: F401  (legacy private path)

__all__ = ["LeVLJEPA", "LeVLJEPALoss", "levljepa"]
