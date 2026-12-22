"""TWIST: Twin Class Distribution Estimation.

A siamese network terminated by a softmax classifies two augmented views of
an image into ``C`` latent classes, end-to-end and without labels. The loss
makes the two class distributions agree (consistency), makes each of them
confident (sharpness), and spreads the predictions evenly over the classes
(diversity). The last two terms maximise the mutual information between an
image and its predicted class, which rules out collapsed solutions without a
stop-gradient, a momentum encoder, negative pairs, or a clustering step.

References:
    Wang, Kong, Zhang, Liu, Li. "Self-Supervised Learning by Estimating Twin
    Class Distributions." arXiv 2021. https://arxiv.org/abs/2110.07402

Example::

    import lightning as pl
    from stable_pretraining.methods import TWIST

    model = TWIST(encoder_name="vit_small_patch16_224")
    model.optim = {"optimizer": {"type": "AdamW", "lr": 3e-4}}

    # ``dataloader`` yields ``{"views": [view_1, view_2]}`` batches, e.g.
    # built with ``stable_pretraining.data.transforms.MultiViewTransform``.
    trainer = pl.Trainer(max_epochs=300)
    trainer.fit(model, dataloader)
"""

from dataclasses import dataclass
from typing import Optional, Sequence, Union

import torch
import torch.nn as nn
from transformers.utils import ModelOutput

from stable_pretraining import Module
from stable_pretraining.backbone import from_timm
from stable_pretraining.forward import twist as twist_forward
from stable_pretraining.losses import TWISTLoss


@dataclass
class TWISTOutput(ModelOutput):
    """Output from TWIST forward pass.

    :ivar loss: TWIST loss (0 in eval mode)
    :ivar embedding: Backbone features [B, D] in eval mode, [2B, D] in train mode
    :ivar projection: Class logits (before the softmax) [2B, C] (None in eval mode)
    """

    loss: torch.Tensor = None
    embedding: torch.Tensor = None
    projection: Optional[torch.Tensor] = None


def _build_twist_projector(
    in_dim: int,
    hidden_dims: Sequence[int],
    norm_before_softmax: bool = True,
) -> nn.Module:
    """TWIST head: (Linear -> BN -> ReLU) stacked, then Linear -> BN(no affine).

    Args:
        in_dim: Backbone output dimension.
        hidden_dims: Hidden dimensions followed by the number of classes
            ``C``, e.g. ``(4096, 4096, 4096)``.
        norm_before_softmax: Append the batch normalisation without affine
            parameters that the paper places right before the softmax ("NBS").

    Returns:
        The head as an ``nn.Sequential``.

    Note:
        Every normalisation layer is a plain ``nn.BatchNorm1d``. Under DDP
        their statistics, including those of the layer before the softmax,
        are therefore computed per process (per GPU), unless the Trainer
        converts them to ``SyncBatchNorm`` with ``sync_batchnorm=True``.
    """
    if len(hidden_dims) < 1:
        raise ValueError(
            "hidden_dims must contain at least one entry (the number of classes)"
        )
    layers = []
    prev = in_dim
    for i, dim in enumerate(hidden_dims):
        is_last = i == len(hidden_dims) - 1
        # A bias before a BatchNorm is redundant, but the last layer keeps one
        # when no normalisation follows (the ``norm_before_softmax=False``
        # ablation), as in the official head.
        bias = is_last and not norm_before_softmax
        layers.append(nn.Linear(prev, dim, bias=bias))
        if not is_last:
            layers.append(nn.BatchNorm1d(dim))
            layers.append(nn.ReLU(inplace=True))
        elif norm_before_softmax:
            layers.append(nn.BatchNorm1d(dim, affine=False))
        prev = dim
    return nn.Sequential(*layers)


class TWIST(Module):
    """TWIST: self-supervised learning by estimating twin class distributions.

    Architecture:
        - **Backbone**: any feature extractor producing a flat [B, D] embedding
          (timm ViT/ResNet with the head removed)
        - **Projector**: MLP mapping features to ``C`` class logits, ending with
          a batch normalisation without affine parameters
        - **Loss**: :class:`~stable_pretraining.losses.TWISTLoss` on the softmax
          of the two views' logits

    As in the official implementation, the two views are concatenated and go
    through the backbone and the projector in a single pass, so every batch
    normalisation layer sees both views jointly.

    This class implements the symmetric two-view objective used for CNNs in
    the paper. The multi-crop strategy, the self-labeling stage and the
    momentum encoder used for the ViT results are not implemented.

    :param encoder_name: timm model name (e.g. ``"vit_small_patch16_224"``,
        ``"resnet50"``) or a pre-instantiated ``nn.Module`` whose ``forward``
        returns a ``[B, D]`` tensor.
    :param projector_dims: Hidden dimensions of the MLP projector followed by
        the number of classes ``C``. ``(4096, 4096, 4096)`` is the paper's
        representation-learning setting; use a last entry equal to the number
        of semantic classes for unsupervised classification.
    :param sharpness_weight: Weight ``alpha`` of the sharpness term (1.0 for
        ResNets in the paper, 0.4 for ViTs). The default is the ResNet value
        for any encoder; the paper's ViT setting also relies on the momentum
        encoder, which this class does not implement.
    :param diversity_weight: Weight ``beta`` of the diversity term.
    :param norm_before_softmax: Keep the batch normalisation before the
        softmax. Disabling it reproduces the paper's ablation and is expected
        to hurt.
    :param low_resolution: Adapt first conv for 32x32 inputs (CIFAR-style).
    :param pretrained: Load pretrained timm weights for the encoder.

    Note:
        - Called as ``model(batch, stage="fit")``, the way
          :class:`~stable_pretraining.Module` training and validation steps
          call it, the class runs :func:`~stable_pretraining.forward.twist` on
          the batch dict (``{"views": [view_1, view_2]}`` in training, a single
          ``"image"`` in evaluation) and returns its output dict, so it trains
          with :class:`~stable_pretraining.Manager`. The loss and its three
          terms are logged as ``{stage}/loss`` and ``{stage}/twist_*``.
        - Set ``model.optim`` to choose the optimizer; without it ``Module``
          falls back to AdamW with a cosine schedule.
        - Under DDP every batch normalisation of the head, including the one
          before the softmax, uses the statistics of its own process (per
          GPU), not of the global batch, because they are plain
          ``nn.BatchNorm1d`` layers. Create the Trainer with
          ``sync_batchnorm=True`` to convert them to ``SyncBatchNorm`` and
          use global statistics. The diversity term of the loss uses the
          global batch in both cases. The official implementation uses
          ``SyncBatchNorm`` throughout: over all processes, except for the
          layer before the softmax, which it synchronises over groups of
          processes that hold ``bunch_size`` (256 by default) images.

    Example::

        model = TWIST(
            encoder_name="vit_small_patch16_224",
            projector_dims=(4096, 4096, 4096),
        )

        v1 = torch.randn(64, 3, 224, 224)
        v2 = torch.randn(64, 3, 224, 224)
        out = model(v1, v2)
        out.loss.backward()

        # eval: single view, no loss
        model.eval()
        out = model(v1)
        features = out.embedding  # [64, embed_dim]
    """

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_dims: Sequence[int] = (4096, 4096, 4096),
        sharpness_weight: float = 1.0,
        diversity_weight: float = 1.0,
        norm_before_softmax: bool = True,
        low_resolution: bool = False,
        pretrained: bool = False,
    ):
        super().__init__()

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

        projector_dims = list(projector_dims)
        self.projector = _build_twist_projector(
            embed_dim, projector_dims, norm_before_softmax=norm_before_softmax
        )
        self.n_classes = projector_dims[-1]
        self.twist_loss = TWISTLoss(
            sharpness_weight=sharpness_weight, diversity_weight=diversity_weight
        )

    def forward(
        self,
        view1: Union[torch.Tensor, dict],
        view2: Optional[Union[torch.Tensor, str]] = None,
        stage: Optional[str] = None,
    ) -> Union[TWISTOutput, dict]:
        """Run TWIST on two views, or on a batch dict with a stage.

        Called as ``model(batch, stage="fit")`` (or ``model(batch, "fit")``,
        as :class:`~stable_pretraining.callbacks.OnlineProbe` does), it runs
        :func:`~stable_pretraining.forward.twist` on the batch dict and returns
        its output dict. Called on image tensors, it returns a
        :class:`TWISTOutput`; with ``view2=None`` it only embeds ``view1``.

        :param view1: First augmented view [B, C, H, W] (or single view at
            eval), or a batch dict.
        :param view2: Second augmented view [B, C, H, W]. If ``None``, returns
            only the backbone embedding (eval mode). With a batch dict,
            optionally the stage.
        :param stage: Stage name, required with a batch dict.
        :return: :class:`TWISTOutput`, or the forward function's dict.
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
            return twist_forward(self, view1, stage)

        if view2 is None:
            embedding = self.backbone(view1)
            return TWISTOutput(
                loss=torch.zeros((), device=embedding.device, dtype=embedding.dtype),
                embedding=embedding,
                projection=None,
            )

        # One concatenated pass, as in forward.twist: batch-norm statistics
        # span both views.
        embedding = self.backbone(torch.cat([view1, view2], dim=0))
        logits = self.projector(embedding)
        loss = self.twist_loss(*logits.chunk(2, dim=0))
        return TWISTOutput(loss=loss, embedding=embedding, projection=logits)
