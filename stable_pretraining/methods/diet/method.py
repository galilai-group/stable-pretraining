"""DIET: Datum Index as Target.

Self-supervised learning without a projector, a second view or a teacher:
every training image is its own class. A bias-free linear classifier on top of
the backbone predicts each image's stable dataset index, trained with a
label-smoothed cross-entropy.

References:
    Balestriero. "Unsupervised Learning on a DIET: Datum IndEx as Target Free
    of Self-Supervision, Reconstruction, Projector Head." 2023.
    https://arxiv.org/abs/2302.10260
"""

from typing import Optional, Union

import torch
import torch.nn as nn

from stable_pretraining.backbone import from_timm
from stable_pretraining.methods._base import Method, MethodOutput, trains_when

from .forward import diet
from .meta import META

__all__ = ["DIET", "DIETOutput"]


#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
DIETOutput = MethodOutput


@trains_when(lambda images, sample_idx=None, label=None: sample_idx is not None)
def _images_and_indices(
    images: torch.Tensor,
    sample_idx: Optional[torch.Tensor] = None,
    label: Optional[torch.Tensor] = None,
) -> dict:
    """Pack images and their dataset indices into DIET's batch dict."""
    batch = {"image": images}
    if sample_idx is not None:
        batch["sample_idx"] = sample_idx
    if label is not None:
        batch["label"] = label
    return batch


class DIET(Method):
    """DIET: predict each training image's dataset index :cite:`balestriero2023unsupervised`.

    The paper's CIFAR-100 recipe uses ``encoder_name="resnet18",
    low_resolution=True``, ``num_samples=50_000`` and label smoothing 0.8,
    trained with AdamW (lr 1e-3, weight decay 0.05).

    :param encoder_name: timm model name or pre-built ``nn.Module`` returning
        ``[B, D]`` features.
    :param num_samples: Number of training examples; the index classifier has
        one output per example (default 50,000, CIFAR).
    :param label_smoothing: Cross-entropy label smoothing (default 0.8).
    :param low_resolution: Adapt first conv for low-res input.
    :param pretrained: Load pretrained timm weights.

    Example:
        ::

            model = DIET("resnet18", num_samples=50_000, low_resolution=True)
            model.optim = {
                "optimizer": {"type": "AdamW", "lr": 1e-3, "weight_decay": 0.05}
            }
            spt.Manager(trainer=trainer, module=model, data=data)()

            # Called directly: images and their dataset indices (train mode)
            out = model(images, sample_idx)  # runs forward.diet with stage "fit"
            out.loss.backward()
            model.eval()
            features = model(images).embedding  # eval: loss is zero
    """

    forward_fn = diet
    meta = META
    inputs = _images_and_indices

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        num_samples: int = 50_000,
        label_smoothing: float = 0.8,
        low_resolution: bool = False,
        pretrained: bool = False,
    ):
        super().__init__()
        if num_samples < 1:
            raise ValueError("num_samples must be positive")
        if not 0.0 <= label_smoothing < 1.0:
            raise ValueError("label_smoothing must be in [0, 1)")

        if isinstance(encoder_name, str):
            self.backbone = from_timm(
                encoder_name,
                num_classes=0,
                low_resolution=low_resolution,
                pretrained=pretrained,
            )
        else:
            self.backbone = encoder_name

        with torch.no_grad():
            embed_dim = self.backbone(torch.zeros(1, 3, 224, 224)).shape[-1]
        self.embed_dim = embed_dim

        self.num_samples = num_samples
        self.label_smoothing = label_smoothing
        self.index_classifier = nn.Linear(embed_dim, num_samples, bias=False)
