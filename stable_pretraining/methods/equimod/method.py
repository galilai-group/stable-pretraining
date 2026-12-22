"""EquiMod: an equivariance module on top of SimCLR.

Adds a second, *equivariant* latent space to SimCLR. An augmentation-conditioned
predictor maps the embedding of the un-augmented image to the embedding of each
augmented view, given the parameters of the augmentation that produced it. The
prediction is trained with a second NT-Xent loss, added to the usual invariance
loss, so the backbone keeps augmentation-related information that a purely
invariant objective would discard.

Two entry points, sharing one implementation:

- :func:`stable_pretraining.forward.equimod`, the forward function, which runs
  on any :class:`~stable_pretraining.Module` that owns a backbone, a projector
  and an :class:`EquivarianceModule`.
- :class:`EquiMod`, a :class:`~stable_pretraining.Module` with those components
  pre-wired; called with a batch dict and a stage it runs that function, and
  called with tensors it returns an :class:`EquiModOutput`.

References:
    Devillers & Lefort. "EquiMod: An Equivariance Module to Improve
    Self-Supervised Learning." ICLR 2023. https://arxiv.org/abs/2211.01244

Example::

    import stable_pretraining as spt

    model = spt.EquiMod(encoder_name="resnet18", low_resolution=True)

    # ``batch`` comes from a MultiViewTransform with three pipelines,
    # [un-augmented, augmented, augmented]
    out = model(batch, stage="fit")
    out["loss"].backward()
"""

from typing import Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from stable_pretraining.backbone import from_timm
from stable_pretraining.losses import NTXEntLoss
from stable_pretraining.methods._base import Method, MethodOutput
from stable_pretraining.methods._common import _build_projector

from .forward import equimod
from .meta import META
from .modules import EquivarianceModule, _Stats

__all__ = ["EquiMod", "EquiModOutput"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
EquiModOutput = MethodOutput


def _equimod_views(
    view1: torch.Tensor,
    view2: Optional[torch.Tensor] = None,
    original: Optional[torch.Tensor] = None,
    params1: Optional[torch.Tensor] = None,
    params2: Optional[torch.Tensor] = None,
    label: Optional[torch.Tensor] = None,
) -> dict:
    """Pack EquiMod's tensor inputs into the batch :func:`equimod` expects.

    ``model(view1)`` gives ``{"image": view1}`` (embedding only).
    ``model(view1, view2, original=..., params1=..., params2=...)`` gives the
    three views ``[original, view1, view2]``, the augmented ones carrying their
    raw parameter vectors under ``"augmentation_params"``.
    """
    if view2 is None:
        batch = {"image": view1}
        if label is not None:
            batch["label"] = label
        return batch
    if original is None or params1 is None or params2 is None:
        raise ValueError(
            "EquiMod training needs the un-augmented images and both views' "
            "augmentation parameters: model(view1, view2, original=..., "
            "params1=..., params2=...)."
        )
    views = [
        {"image": original},
        {"image": view1, "augmentation_params": params1},
        {"image": view2, "augmentation_params": params2},
    ]
    if label is not None:
        for view in views:
            view["label"] = label
    return {"views": views}


class EquiMod(Method):
    """EquiMod: SimCLR with an augmentation-conditioned equivariance module :cite:`devillers2023equimod`.

    Architecture:
        - **Backbone**: any feature extractor producing a flat [B, D] embedding
          (timm ViT/ResNet with the head removed), run once over
          ``[un-augmented, view1, view2]``.
        - **Projector** and ``simclr_loss``: SimCLR's invariance head and
          NT-Xent loss on the two augmented views.
        - ``equi``: an :class:`EquivarianceModule`. Its predictor maps
          ``[equivariant embedding of the un-augmented image, parameter
          embedding]`` to the predicted equivariant embedding of each view.
        - ``equi_loss``: NT-Xent loss between each view's equivariant
          embedding and its prediction.
        - **Loss**: ``NT-Xent(z1, z2) + equi_weight * NT-Xent(y, y_hat)``.

    Note:
        Follows the official implementation where it differs from the paper:
        the equivariance loss is a standard NT-Xent over ``[y, y_hat]``, so
        the other view of the same image and the other predictions act as
        negatives (Eq. 4 of the paper excludes the sibling view). The
        projectors and the predictor reuse SimCLR's projector builder, whose
        final batch norm has a learnable scale (official: ``affine=False``).

        Under DDP both NT-Xent terms, invariance and equivariance, score each
        rank's anchors against candidates gathered from all ranks, so their
        negatives are those of the global batch. Batch-norm statistics are
        per GPU: with ``param_stats=None`` each rank standardises the
        augmentation parameters with its own local batch, and the same holds
        for the batch norms of the backbone, the projectors and the
        predictor. They are global only if the model is converted to
        ``SyncBatchNorm`` (e.g. ``Trainer(sync_batchnorm=True)``, as in the
        official multi-GPU run). A fixed ``param_stats`` applies the same
        values on every rank.

    :param encoder_name: timm model name or a pre-instantiated ``nn.Module``
        whose ``forward`` returns a ``[B, D]`` tensor.
    :param projector_dims: Hidden + output dimensions of the invariance projector.
    :param temperature: Temperature of the invariance NT-Xent loss.
    :param equi_projector_dims: Hidden + output dimensions of the equivariance
        projector.
    :param equi_temperature: Temperature of the equivariance NT-Xent loss.
    :param equi_weight: Weight ``lambda`` of the equivariance loss.
    :param param_dim: Size of the augmentation-parameter vector (15 for
        crop + flip + colour jitter + grayscale, 17 with Gaussian blur).
    :param param_projector_dims: Hidden + output dimensions of the parameter
        projector.
    :param predictor_hidden_dims: Hidden dimensions of the predictor. Empty
        gives the single linear layer used in the paper.
    :param param_stats: Optional ``(mean, std)`` of the parameter vector, each
        a tensor or sequence of length ``param_dim``, used to standardise it.
        If ``None``, a non-affine batch norm standardises it instead, with the
        statistics of the local (per-GPU) batch.
    :param param_keys: Optional keyword overrides for
        :meth:`EquivarianceModule.augmentation_params` (e.g.
        ``{"blur": "PILGaussianBlur"}`` with ``param_dim=17``).
    :param low_resolution: Adapt first conv for 32x32 inputs (CIFAR-style).
    :param pretrained: Load pretrained timm weights for the encoder.

    The optimizer is the :class:`~stable_pretraining.Module` default unless
    set as ``model.optim = {...}`` (see ``benchmarks/cifar10/equimod-resnet18.py``
    for the official LARS recipe).

    Example::

        model = EquiMod(encoder_name="resnet18", low_resolution=True)

        # tensors: the un-augmented images, two augmented views and the raw
        # parameter vectors of the augmentations that produced them
        out = model(
            v1,
            v2,
            original=x0,
            params1=EquivarianceModule.augmentation_params(view1_dict),
            params2=EquivarianceModule.augmentation_params(view2_dict),
        )  # train mode: runs forward.equimod with stage "fit"
        out.loss.backward()

        # batch dict from a three-view MultiViewTransform, as Manager calls it
        out = model(batch, stage="fit")  # runs forward.equimod

        # eval: single view, embedding only (out.loss is None)
        model.eval()
        features = model(images).embedding
    """

    forward_fn = equimod
    meta = META
    inputs = _equimod_views

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_dims: Sequence[int] = (2048, 2048, 128),
        temperature: float = 0.5,
        equi_projector_dims: Sequence[int] = (2048, 2048, 128),
        equi_temperature: float = 0.2,
        equi_weight: float = 1.0,
        param_dim: int = 15,
        param_projector_dims: Sequence[int] = (128,),
        predictor_hidden_dims: Sequence[int] = (),
        param_stats: Optional[Tuple[_Stats, _Stats]] = None,
        param_keys: Optional[Mapping[str, Optional[str]]] = None,
        low_resolution: bool = False,
        pretrained: bool = False,
    ):
        super().__init__(
            hparams={
                "temperature": temperature,
                "equi_temperature": equi_temperature,
                "equi_weight": equi_weight,
                "param_dim": param_dim,
            }
        )

        if isinstance(encoder_name, str):
            self.backbone = from_timm(
                encoder_name,
                num_classes=0,
                low_resolution=low_resolution,
                pretrained=pretrained,
            )
        else:
            self.backbone = encoder_name

        # Detect embedding dimension by running a tiny dummy input
        with torch.no_grad():
            embed_dim = self.backbone(torch.zeros(1, 3, 224, 224)).shape[-1]
        self.embed_dim = embed_dim

        self.projector = _build_projector(embed_dim, list(projector_dims))
        self.simclr_loss = NTXEntLoss(temperature=temperature)
        self.equi = EquivarianceModule(
            embed_dim,
            projector_dims=equi_projector_dims,
            param_dim=param_dim,
            param_projector_dims=param_projector_dims,
            predictor_hidden_dims=predictor_hidden_dims,
            param_stats=param_stats,
            weight=equi_weight,
            param_keys=param_keys,
        )
        self.equi_loss = NTXEntLoss(temperature=equi_temperature)
