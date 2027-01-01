"""TS2Vec: Towards Universal Representation of Time Series.

Self-supervised time-series representation learning by hierarchical
instance and temporal contrast between two overlapping random crops of the
same series, encoded with a dilated convolutional network under random
timestamp masking. Evaluation uses the cumulative average of the encoder
weights over all optimizer updates.

References:
    Yue et al. "TS2Vec: Towards Universal Representation of Time Series."
    AAAI 2022. https://arxiv.org/abs/2106.10466

Example::

    import stable_pretraining as spt

    # batches are dicts with ``"series"`` of shape [B, T, C]
    model = spt.TS2Vec(input_dims=1)
    spt.Manager(trainer=trainer, module=model, data=data)()
"""

from typing import Optional

import torch
from torch.optim.swa_utils import AveragedModel

from stable_pretraining.backbone.ts2vec import TS2VecEncoder
from stable_pretraining.methods._base import Method, MethodOutput, trains_when

from .callbacks import TS2VecAveraging
from .forward import ts2vec
from .loss import TS2VecLoss
from .meta import META

__all__ = ["TS2Vec", "TS2VecOutput"]


#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
TS2VecOutput = MethodOutput


@trains_when(lambda view1, view2=None, overlap=None, label=None: view2 is not None)
def _series(
    view1: torch.Tensor,
    view2: Optional[torch.Tensor] = None,
    overlap: Optional[int] = None,
    label: Optional[torch.Tensor] = None,
) -> dict:
    """Pack one series batch, or two pre-cropped contexts, into TS2Vec's batch dict."""
    if view2 is None:
        if overlap is not None:
            raise TypeError("overlap is only used with two contexts (view1, view2)")
        batch = {"series": view1}
        if label is not None:
            batch["label"] = label
        return batch
    if label is not None:
        raise TypeError("label is only used with a single series batch")
    return {"views": [{"series": view1}, {"series": view2}], "overlap": overlap}


class TS2Vec(Method):
    """TS2Vec: hierarchical contrastive learning for time series :cite:`yue2022ts2vec`.

    Architecture:
        - **Backbone**: :class:`~stable_pretraining.backbone.TS2VecEncoder`
          (input projection, random timestamp masking, dilated residual
          convolutions); no projector
        - **Loss**: :class:`~stable_pretraining.losses.TS2VecLoss`
          (instance + temporal contrast, max-pooled over time scales)
        - **Inference encoder**: cumulative average of the backbone over the
          initial weights and every completed optimizer update, maintained by
          :class:`~stable_pretraining.callbacks.TS2VecAveraging` (installed
          automatically)

    The default optimizer is AdamW (lr 0.001, weight decay 0.01) with a
    constant learning rate, as in the reference implementation; override it by
    assigning ``model.optim``.

    :param input_dims: Number of input channels C of the ``[B, T, C]`` series.
    :param output_dims: Representation dimension per timestamp (default 320).
    :param hidden_dims: Hidden convolution width (default 64).
    :param depth: Number of hidden residual blocks before the output block
        (default 10).
    :param alpha: Weight of instance contrast; temporal contrast uses
        ``1 - alpha`` (default 0.5).
    :param temporal_unit: First hierarchy level with temporal contrast
        (default 0).

    Note:
        Instance negatives are local to each rank, as in the single-device
        reference. DDP averages gradients without gathering representations;
        increasing world size does not increase the instance negative pool.
        See :class:`~stable_pretraining.losses.TS2VecLoss` for batch semantics.

    Example::

        model = TS2Vec(input_dims=1)

        # Train mode: random overlapping contexts, as in training
        series = torch.randn(8, 100, 1)
        out = model(series)  # runs forward.ts2vec with stage "fit"
        out.loss.backward()

        # Two given contexts whose last/first ``overlap`` timestamps coincide
        out = model(series[:, :60], series[:, 20:], overlap=40)
        out.loss.backward()

        # eval: single input, no loss, averaged encoder
        model.eval()
        out = model(series)
        features = out.embedding  # [8, 320]
    """

    forward_fn = ts2vec
    meta = META
    inputs = _series

    def __init__(
        self,
        input_dims: int,
        output_dims: int = 320,
        hidden_dims: int = 64,
        depth: int = 10,
        alpha: float = 0.5,
        temporal_unit: int = 0,
    ) -> None:
        super().__init__(
            hparams=dict(
                input_dims=input_dims,
                output_dims=output_dims,
                hidden_dims=hidden_dims,
                depth=depth,
                alpha=alpha,
                temporal_unit=temporal_unit,
            ),
        )
        self.backbone = TS2VecEncoder(input_dims, output_dims, hidden_dims, depth)
        self.embed_dim = output_dims
        self.ts2vec_loss = TS2VecLoss(alpha=alpha, temporal_unit=temporal_unit)
        self.averaged_backbone = AveragedModel(self.backbone)
        self.averaged_backbone.update_parameters(self.backbone)
        self.averaged_backbone.requires_grad_(False)
        self.averaged_backbone.eval()
        self.optim = {
            "optimizer": {"type": "AdamW", "lr": 0.001, "weight_decay": 0.01},
            "scheduler": {"type": "ConstantLR", "factor": 1.0},
        }

    def configure_callbacks(self) -> list[TS2VecAveraging]:
        """Install weight averaging after completed backbone optimizer steps."""
        return [TS2VecAveraging()]

    def train(self, mode: bool = True) -> "TS2Vec":
        """Keep the inference encoder deterministic while training the backbone."""
        super().train(mode)
        if hasattr(self, "averaged_backbone"):
            self.averaged_backbone.eval()
        return self
