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

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.utils import ModelOutput

from stable_pretraining import Module
from stable_pretraining.backbone import from_timm
from stable_pretraining.forward import equimod
from stable_pretraining.losses import NTXEntLoss
from stable_pretraining.methods.simclr import _build_projector


_Stats = Union[torch.Tensor, Sequence[float]]


class EquivarianceModule(nn.Module):
    """The EquiMod equivariance branch, everything after the backbone.

    Holds the equivariance projector, the augmentation-parameter projector and
    the predictor, and knows how to read the augmentation parameters that the
    library's transforms record in each view. It is the one extra attribute an
    :class:`~stable_pretraining.Module` needs to run
    :func:`stable_pretraining.forward.equimod`; :class:`EquiMod` owns one as
    ``self.equi``.

    Note:
        Under DDP the batch-norm standardisation of the augmentation
        parameters (``param_stats=None``) uses per-GPU statistics: each rank
        standardises with the mean and variance of its own local batch, as do
        the batch norms inside the projectors and the predictor. They are
        global only if the model is converted to ``SyncBatchNorm`` (e.g.
        ``Trainer(sync_batchnorm=True)``). A fixed ``param_stats`` applies the
        same values on every rank.

    Args:
        embed_dim: Backbone output dimension.
        projector_dims: Hidden + output dimensions of the equivariance
            projector.
        param_dim: Size of the augmentation-parameter vector (15 for
            crop + flip + colour jitter + grayscale, 17 with Gaussian blur).
        param_projector_dims: Hidden + output dimensions of the parameter
            projector.
        predictor_hidden_dims: Hidden dimensions of the predictor. Empty gives
            the single linear layer used in the paper.
        param_stats: Optional ``(mean, std)`` of the parameter vector, each a
            tensor or sequence of length ``param_dim``, used to standardise
            it. If ``None``, a non-affine batch norm standardises it instead,
            with the statistics of the local (per-GPU) batch.
        weight: Weight ``lambda`` of the equivariance loss in the total loss.
        param_keys: Optional keyword overrides for :meth:`augmentation_params`
            (e.g. ``{"blur": "PILGaussianBlur"}``), used by
            :meth:`params_from_view`.
    """

    def __init__(
        self,
        embed_dim: int,
        projector_dims: Sequence[int] = (2048, 2048, 128),
        param_dim: int = 15,
        param_projector_dims: Sequence[int] = (128,),
        predictor_hidden_dims: Sequence[int] = (),
        param_stats: Optional[Tuple[_Stats, _Stats]] = None,
        weight: float = 1.0,
        param_keys: Optional[Mapping[str, Optional[str]]] = None,
    ):
        super().__init__()
        self.weight = weight
        self.param_dim = param_dim
        self.param_keys = dict(param_keys or {})

        self.projector = _build_projector(embed_dim, list(projector_dims))
        out_dim = list(projector_dims)[-1]
        self.param_projector = _build_projector(
            param_dim, list(param_projector_dims), final_bn_no_bias=False
        )
        self.predictor = _build_projector(
            out_dim + list(param_projector_dims)[-1],
            [*predictor_hidden_dims, out_dim],
        )

        if param_stats is None:
            self.param_norm = nn.BatchNorm1d(param_dim, affine=False)
        else:
            mean, std = (torch.as_tensor(s, dtype=torch.float) for s in param_stats)
            if mean.shape != (param_dim,) or std.shape != (param_dim,):
                raise ValueError(
                    f"param_stats must be two tensors of shape [{param_dim}], "
                    f"got {tuple(mean.shape)} and {tuple(std.shape)}"
                )
            if not (std > 0).all():
                raise ValueError(
                    "param_stats std must be strictly positive; use 1.0 for "
                    "parameters that are constant under your augmentations"
                )
            self.param_norm = None
            self.register_buffer("param_mean", mean)
            self.register_buffer("param_std", std)

    @staticmethod
    def augmentation_params(
        view: Mapping[str, torch.Tensor],
        crop: Optional[str] = "RandomResizedCrop",
        flip: Optional[str] = "RandomHorizontalFlip",
        jitter: Optional[str] = "ColorJitter",
        grayscale: Optional[str] = "RandomGrayscale",
        blur: Optional[str] = None,
    ) -> torch.Tensor:
        """Assemble the augmentation-parameter vector of one collated view.

        The transforms in ``stable_pretraining.data.transforms`` record what
        they sampled under their class name in the sample dict. This gathers
        those records into the layout of the official implementation:

        - ``[0:4]`` crop: top, left, height, width
        - ``[4]`` flip: 1 if flipped
        - ``[5]`` colour jitter applied, ``[6:10]`` order of its four
          operations, ``[10:14]`` brightness, contrast, saturation, hue factors
        - ``[14]`` grayscale: 1 if applied
        - ``[15:17]`` blur applied, sigma (only when ``blur`` is given)

        A skipped colour jitter is recorded as zeros by the transform; it is
        re-encoded here as the identity (order ``0,1,2,3``, factors
        ``1,1,1,0``) so that "not applied" and "applied with neutral factors"
        are close in parameter space.

        Args:
            view: One entry of ``batch["views"]`` after collation.
            crop: Key of the ``RandomResizedCrop`` record, or ``None`` to skip.
            flip: Key of the ``RandomHorizontalFlip`` record, or ``None``.
            jitter: Key of the ``ColorJitter`` record, or ``None``.
            grayscale: Key of the ``RandomGrayscale`` record, or ``None``.
            blur: Key of the ``PILGaussianBlur`` or ``GaussianBlur`` record,
                or ``None``.

        Returns:
            Float tensor of shape ``[B, P]``.
        """

        def record_of(key: str) -> torch.Tensor:
            if key not in view:
                raise KeyError(
                    f"view carries no {key!r} parameter record (keys: "
                    f"{sorted(view)}); add that transform to the augmented "
                    "pipelines or pass None for it"
                )
            return view[key].float()

        parts = []
        if crop is not None:
            parts.append(record_of(crop))
        if flip is not None:
            parts.append(record_of(flip).unsqueeze(1))
        if jitter is not None:
            record = record_of(jitter)
            factors, order = record[:, :4], record[:, 4:]
            # ``order`` is a permutation of 0..3 when applied, all zeros when skipped
            applied = order.sum(dim=1, keepdim=True) > 0
            factors = torch.where(applied, factors, factors.new_tensor([1, 1, 1, 0]))
            order = torch.where(applied, order, order.new_tensor([0, 1, 2, 3]))
            parts += [applied.float(), order, factors]
        if grayscale is not None:
            parts.append(record_of(grayscale).unsqueeze(1))
        if blur is not None:
            # GaussianBlur records (sigma_x, sigma_y), always equal
            record = record_of(blur)
            sigma = record.reshape(record.shape[0], -1)[:, :1]
            parts += [(sigma > 0).float(), sigma]
        return torch.cat(parts, dim=1)

    def params_from_view(self, view: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """:meth:`augmentation_params` with this module's ``param_keys`` applied."""
        return self.augmentation_params(view, **self.param_keys)

    def normalize_params(self, params: torch.Tensor) -> torch.Tensor:
        """Standardise the raw parameter vector, [N, param_dim]."""
        if params.shape[-1] != self.param_dim:
            raise ValueError(
                f"expected augmentation parameters of size {self.param_dim} "
                f"(param_dim), got {params.shape[-1]}"
            )
        params = params.to(self.param_projector[0].weight.dtype)
        if self.param_norm is not None:
            return self.param_norm(params)
        return (params - self.param_mean) / self.param_std

    def forward(
        self,
        h_original: torch.Tensor,
        h_views: torch.Tensor,
        params: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict the augmented views' equivariant embeddings.

        Args:
            h_original: Backbone features of the un-augmented images, [B, D].
            h_views: Backbone features of the augmented views, [V*B, D],
                view-major (all of view 1, then all of view 2, ...).
            params: Augmentation parameters in the same order, [V*B, param_dim].

        Returns:
            ``(y_views, y_hat, gain)``: the views' equivariant embeddings
            [V*B, K], their predictions [V*B, K], and the detached mean of
            ``cos(y, y_hat) - cos(y, y_original)``.
        """
        B = h_original.shape[0]
        n_views, remainder = divmod(h_views.shape[0], B)
        if remainder:
            raise ValueError(
                f"h_views has {h_views.shape[0]} rows, not a multiple of the "
                f"{B} un-augmented images; expected view-major [V*B, D]"
            )
        # One projector pass over [original, views] so batch-norm statistics
        # are shared by all of them, as in the official implementation.
        y = self.projector(torch.cat([h_original, h_views], dim=0))
        y_original = y[:B].repeat(n_views, 1)
        y_views = y[B:]
        p = self.param_projector(self.normalize_params(params))
        y_hat = self.predictor(torch.cat([y_original, p], dim=1))
        with torch.no_grad():
            gain = (
                F.cosine_similarity(y_views, y_hat)
                - F.cosine_similarity(y_views, y_original)
            ).mean()
        return y_views, y_hat, gain


@dataclass
class EquiModOutput(ModelOutput):
    """Output from the EquiMod tensor forward pass.

    :ivar loss: ``invariance + equi_weight * equivariance`` (0 in eval mode)
    :ivar embedding: Backbone features [B, D] in eval mode, [2B, D] of the two
        augmented views in train mode
    :ivar projection: Invariance projector outputs [2B, P] (None in eval mode)
    :ivar equi_projection: Equivariant embeddings of the two views [2B, K]
        (None in eval mode)
    :ivar equi_prediction: Their predictions from the un-augmented image and
        the augmentation parameters [2B, K] (None in eval mode)
    """

    loss: torch.Tensor = None
    embedding: torch.Tensor = None
    projection: Optional[torch.Tensor] = None
    equi_projection: Optional[torch.Tensor] = None
    equi_prediction: Optional[torch.Tensor] = None


class EquiMod(Module):
    """EquiMod: SimCLR with an augmentation-conditioned equivariance module.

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
        )
        out.loss.backward()

        # batch dict from a three-view MultiViewTransform, as Manager calls it
        out = model(batch, stage="fit")  # runs forward.equimod

        # eval: single view, no loss
        model.eval()
        features = model(images).embedding
    """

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

    def forward(
        self,
        view1: Union[torch.Tensor, dict],
        view2: Optional[Union[torch.Tensor, str]] = None,
        stage: Optional[str] = None,
        original: Optional[torch.Tensor] = None,
        params1: Optional[torch.Tensor] = None,
        params2: Optional[torch.Tensor] = None,
    ) -> Union[EquiModOutput, dict]:
        """Run EquiMod on tensors, or on a batch dict with a stage.

        Called as ``model(batch, stage="fit")`` (or ``model(batch, "fit")``,
        as :class:`~stable_pretraining.callbacks.OnlineProbe` does), it runs
        :func:`~stable_pretraining.forward.equimod` on the batch dict and
        returns its output dict, so the class trains with
        :class:`~stable_pretraining.Manager`. Called on image tensors, it
        returns an :class:`EquiModOutput`; with ``view2=None`` it only embeds
        ``view1`` (loss zero).

        :param view1: First augmented view [B, C, H, W] (or single view at
            eval), or a batch dict.
        :param view2: Second augmented view [B, C, H, W]; with a batch dict,
            optionally the stage.
        :param stage: Stage name, required with a batch dict.
        :param original: Un-augmented images [B, C, H, W] (required with
            ``view2``).
        :param params1: Raw augmentation parameters of ``view1`` [B, param_dim],
            as built by :meth:`EquivarianceModule.augmentation_params`.
        :param params2: Raw augmentation parameters of ``view2`` [B, param_dim].
        :return: :class:`EquiModOutput`, or the forward-function dict.
        """
        if isinstance(view1, dict):
            stage = (
                stage
                if stage is not None
                else (view2 if isinstance(view2, str) else None)
            )
            if stage is None:
                raise ValueError(
                    "A batch dict needs a stage, e.g. model(batch, stage='fit')."
                )
            return equimod(self, view1, stage)

        if view2 is None:
            embedding = self.backbone(view1)
            return EquiModOutput(
                loss=torch.zeros((), device=embedding.device, dtype=embedding.dtype),
                embedding=embedding,
            )

        if original is None or params1 is None or params2 is None:
            raise ValueError(
                "EquiMod training needs the un-augmented images and both views' "
                "augmentation parameters: model(view1, view2, original=..., "
                "params1=..., params2=...)."
            )
        B = original.shape[0]
        # One backbone pass over [original, view1, view2], as forward.equimod
        h = self.backbone(torch.cat([original, view1, view2], dim=0))
        h_views = h[B:]
        z = self.projector(h_views)
        invariance = self.simclr_loss(z[:B], z[B:])
        y_views, y_hat, _ = self.equi(
            h[:B], h_views, torch.cat([params1, params2], dim=0)
        )
        equivariance = self.equi_loss(y_views, y_hat)
        return EquiModOutput(
            loss=invariance + self.equi.weight * equivariance,
            embedding=h_views,
            projection=z,
            equi_projection=y_views,
            equi_prediction=y_hat,
        )
