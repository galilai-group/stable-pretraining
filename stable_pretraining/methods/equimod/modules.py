"""EquiMod's equivariance branch."""

from typing import Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from stable_pretraining.methods._common import _build_projector

__all__ = ["EquivarianceModule"]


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
