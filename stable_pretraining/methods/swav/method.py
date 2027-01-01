"""SwAV: Swapping Assignments between Views.

Online clustering with prototypes — projects features onto a set of
trainable prototypes and uses Sinkhorn-Knopp to compute soft cluster
assignments. The student of one view predicts the assignment of the
other, encouraging consistent clustering across augmentations.

References:
    Caron et al. "Unsupervised Learning of Visual Features by Contrasting
    Cluster Assignments." NeurIPS 2020. https://arxiv.org/abs/2006.09882
"""

from typing import Optional, Sequence, Union

import torch
import torch.nn as nn

from stable_pretraining.backbone import L2Norm, from_timm
from stable_pretraining.losses import SwAVLoss
from stable_pretraining.methods._base import Method, MethodOutput, multi_crop

from .forward import swav
from .meta import META

__all__ = ["SwAV", "SwAVOutput"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
SwAVOutput = MethodOutput


def _projector(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.BatchNorm1d(hidden_dim),
        nn.ReLU(inplace=True),
        nn.Linear(hidden_dim, out_dim),
        L2Norm(),
    )


def _inputs(
    view1: Optional[torch.Tensor] = None,
    view2: Optional[torch.Tensor] = None,
    global_views: Optional[Sequence[torch.Tensor]] = None,
    local_views: Optional[Sequence[torch.Tensor]] = None,
    images: Optional[torch.Tensor] = None,
) -> dict:
    """Pack ``(view1, view2)``, multi-crop views, or ``images`` / a lone ``view1``."""
    if images is not None or (
        view1 is not None and view2 is None and global_views is None
    ):
        return multi_crop(images=images if images is not None else view1)
    if global_views is not None:
        return multi_crop(global_views=global_views, local_views=local_views)
    if view1 is not None and view2 is not None:
        return multi_crop(global_views=[view1, view2])
    raise ValueError(
        "SwAV.forward needs either (view1, view2), (global_views, ...), or images"
    )


class SwAV(Method):
    """SwAV: prototype-based online clustering for SSL :cite:`caron2020unsupervised`.

    :param encoder_name: timm model name or pre-built ``nn.Module``.
    :param projector_dims: ``(hidden, output)`` for the projector
        (default ``(2048, 128)``).
    :param n_prototypes: Number of prototypes (default 3000).
    :param temperature: Temperature for the swapped-prediction softmax
        (default 0.1).
    :param sinkhorn_iterations: Sinkhorn iterations (default 3).
    :param epsilon: Sinkhorn entropy coefficient (default 0.05).
    :param low_resolution: Adapt first conv for low-res input.
    :param pretrained: Load pretrained timm weights.

    Three calling conventions on tensors:

    * ``model(view1, view2)`` — original 2-view (no multi-crop).
    * ``model(global_views=[...], local_views=[...])`` — full multi-crop.
    * ``model(images=...)`` (or ``model(view1)``) — embedding extraction.

    In train mode the first two run :func:`~stable_pretraining.forward.swav`
    with stage ``"fit"``; ``out.loss`` is None in eval mode.
    """

    forward_fn = swav
    meta = META
    inputs = _inputs

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_dims: Sequence[int] = (2048, 128),
        n_prototypes: int = 3000,
        temperature: float = 0.1,
        sinkhorn_iterations: int = 3,
        epsilon: float = 0.05,
        low_resolution: bool = False,
        pretrained: bool = False,
        dynamic_img_size: bool = True,
    ):
        super().__init__()
        if isinstance(encoder_name, str):
            self.backbone = from_timm(
                encoder_name,
                num_classes=0,
                low_resolution=low_resolution,
                pretrained=pretrained,
                dynamic_img_size=dynamic_img_size,
            )
        else:
            self.backbone = encoder_name

        with torch.no_grad():
            embed_dim = self.backbone(torch.zeros(1, 3, 224, 224)).shape[-1]
        self.embed_dim = embed_dim

        proj_hidden, proj_out = projector_dims
        self.projector = _projector(embed_dim, proj_hidden, proj_out)
        self.prototypes = nn.Linear(proj_out, n_prototypes, bias=False)
        self.swav_loss = SwAVLoss(
            temperature=temperature,
            sinkhorn_iterations=sinkhorn_iterations,
            epsilon=epsilon,
        )
