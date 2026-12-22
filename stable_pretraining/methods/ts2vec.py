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

from dataclasses import dataclass
from typing import Optional, Union

import torch
from torch.optim.swa_utils import AveragedModel
from transformers.utils import ModelOutput

from stable_pretraining import Module
from stable_pretraining.backbone.ts2vec import TS2VecEncoder
from stable_pretraining.callbacks.ts2vec import TS2VecAveraging
from stable_pretraining.forward import ts2vec as ts2vec_forward
from stable_pretraining.losses.ts2vec import TS2VecLoss


@dataclass
class TS2VecOutput(ModelOutput):
    """Output from TS2Vec forward pass.

    :ivar loss: Hierarchical contrastive loss (0 in eval mode)
    :ivar embedding: Max-pooled series representations [B, D] in eval mode,
        [2B, D] for two views
    :ivar timestamp_embedding: Timestamp representations [B, T, D] in eval
        mode, [2B, overlap, D] for two views
    """

    loss: torch.Tensor = None
    embedding: torch.Tensor = None
    timestamp_embedding: Optional[torch.Tensor] = None


class TS2Vec(Module):
    """TS2Vec: hierarchical contrastive learning for time series.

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

        # Two contexts whose last/first ``overlap`` timestamps coincide
        series = torch.randn(8, 100, 1)
        out = model(series[:, :60], series[:, 20:], overlap=40)
        out.loss.backward()

        # eval: single input, no loss, averaged encoder
        out = model(series)
        features = out.embedding  # [8, 320]
    """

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

    def forward(
        self,
        view1: Union[torch.Tensor, dict],
        view2: Optional[Union[torch.Tensor, str]] = None,
        stage: Optional[str] = None,
        overlap: Optional[int] = None,
    ) -> Union[TS2VecOutput, dict]:
        """Run TS2Vec on two series contexts, or on a batch dict with a stage.

        Called as ``model(batch, stage="fit")`` (or ``model(batch, "fit")``,
        as :class:`~stable_pretraining.callbacks.OnlineProbe` does), the way
        :class:`~stable_pretraining.Module` training and validation steps call
        it, it runs :func:`~stable_pretraining.forward.ts2vec` (random context
        cropping included) on the batch dict and returns its output dict, so
        the class trains with :class:`~stable_pretraining.Manager`.

        Called on tensors, it returns a :class:`TS2VecOutput`. With
        ``view2=None`` it only embeds ``view1`` [B, T, C] with the averaged
        encoder. Otherwise ``view1`` [B, T1, C] and ``view2`` [B, T2, C] are
        two contexts whose last (``view1``) and first (``view2``) ``overlap``
        timestamps are the same timestamps of the same series; ``overlap``
        defaults to the common length of two equal-length, fully aligned views.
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
            return ts2vec_forward(self, view1, stage)

        if view2 is None:
            with torch.no_grad():
                timestamps = self.averaged_backbone(view1)
            return TS2VecOutput(
                loss=torch.zeros((), device=timestamps.device, dtype=timestamps.dtype),
                embedding=timestamps.amax(dim=1),
                timestamp_embedding=timestamps,
            )

        if overlap is None:
            if view1.shape[1] != view2.shape[1]:
                raise ValueError("Views of different lengths need an explicit overlap.")
            overlap = view1.shape[1]
        if not 1 <= overlap <= min(view1.shape[1], view2.shape[1]):
            raise ValueError("overlap must be in [1, min(T1, T2)].")
        z1 = self.backbone(view1)[:, -overlap:]
        z2 = self.backbone(view2)[:, :overlap]
        loss = self.ts2vec_loss(z1, z2)
        return TS2VecOutput(
            loss=loss,
            embedding=torch.cat([z1.amax(dim=1), z2.amax(dim=1)], dim=0),
            timestamp_embedding=torch.cat([z1, z2], dim=0),
        )

    def configure_callbacks(self) -> list[TS2VecAveraging]:
        """Install weight averaging after completed backbone optimizer steps."""
        return [TS2VecAveraging()]

    def train(self, mode: bool = True) -> "TS2Vec":
        """Keep the inference encoder deterministic while training the backbone."""
        super().train(mode)
        if hasattr(self, "averaged_backbone"):
            self.averaged_backbone.eval()
        return self
