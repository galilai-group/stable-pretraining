"""CMC: Contrastive Multiview Coding.

Self-supervised learning by contrasting different views of the same image,
where the two views are the L (luminance) and ab (chrominance) channels of
CIE Lab color space rather than two independently augmented crops.

References:
    Tian et al. "Contrastive Multiview Coding." ECCV 2020.
    https://arxiv.org/abs/1906.05849

Example::

    from stable_pretraining.methods import CMC
    import lightning as pl

    model = CMC(encoder_name="resnet18", low_resolution=True)

    trainer = pl.Trainer(max_epochs=300)
    trainer.fit(model, dataloader)
"""

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
from transformers.utils import ModelOutput

from stable_pretraining import Module
from stable_pretraining.backbone import from_timm
from stable_pretraining.callbacks.queues import UnsortedQueue
from stable_pretraining.forward import _cmc_bidirectional_loss
from stable_pretraining.forward import cmc as cmc_forward
from stable_pretraining.losses import CLIPLoss


@dataclass
class CMCOutput(ModelOutput):
    """Output from CMC forward pass.

    :ivar loss: Bidirectional L/ab InfoNCE loss (0 in eval mode)
    :ivar embedding: Concatenated L and ab backbone features ``[B, 2D]``
    :ivar projection: Projector outputs ``[2B, P]``, L rows first then ab
        (None in eval mode)
    """

    loss: torch.Tensor = None
    embedding: torch.Tensor = None
    projection: Optional[torch.Tensor] = None


def _build_projector(in_dim: int, hidden_dims: Sequence[int]) -> nn.Module:
    """Simple MLP projector: Linear -> BN -> ReLU -> ... -> Linear.

    :param in_dim: Backbone output dimension
    :param hidden_dims: Sequence of hidden + output dimensions, e.g. (128,)
    """
    if len(hidden_dims) < 1:
        raise ValueError("hidden_dims must contain at least one entry (the output dim)")
    layers = []
    prev = in_dim
    for i, dim in enumerate(hidden_dims):
        layers.append(nn.Linear(prev, dim))
        if i < len(hidden_dims) - 1:
            layers.append(nn.BatchNorm1d(dim))
            layers.append(nn.ReLU(inplace=True))
        prev = dim
    return nn.Sequential(*layers)


def _timm_encoder(
    name: str, in_chans: int, low_resolution: bool, pretrained: bool
) -> nn.Module:
    """Build a timm encoder taking ``in_chans`` input channels."""
    encoder = from_timm(
        name,
        num_classes=0,
        in_chans=in_chans,
        low_resolution=low_resolution,
        pretrained=pretrained,
    )
    # ``from_timm(low_resolution=True)`` rebuilds a ResNet's ``conv1`` with 3
    # input channels whatever ``in_chans`` is: restore the requested count.
    conv1 = getattr(encoder, "conv1", None)
    if isinstance(conv1, nn.Conv2d) and conv1.in_channels != in_chans:
        encoder.conv1 = nn.Conv2d(
            in_chans,
            conv1.out_channels,
            kernel_size=conv1.kernel_size,
            stride=conv1.stride,
            padding=conv1.padding,
            bias=conv1.bias is not None,
        )
    return encoder


class CMC(Module):
    """CMC: contrastive learning across CIE Lab color-space channels.

    Architecture:
        - **backbone_l**: feature extractor for the 1-channel L (luminance) view
        - **backbone_ab**: feature extractor for the 2-channel ab (chrominance) view
        - **projector_l** / **projector_ab**: heads mapping each backbone's
          features to a shared contrastive space (a single linear layer by
          default, as in the official code)
        - **Loss**: bidirectional InfoNCE (:class:`~stable_pretraining.losses.CLIPLoss`)
          between the two projections, plus (when ``queue_length > 0``) a
          per-rank FIFO queue of earlier projections used as extra
          negatives — see :func:`stable_pretraining.forward.cmc` for exactly
          which negatives are local vs. gathered across DDP ranks.

    The paper's ResNet recipe corresponds to ``encoder_name="resnet18"``
    (``low_resolution=True`` for 32x32 inputs).

    :param encoder_name: timm model name (built twice, with ``in_chans=1`` for
        the L view and ``in_chans=2`` for the ab view), or a pre-built
        ``(l_encoder, ab_encoder)`` pair of modules returning ``[B, D]``.
    :param projector_dims: Hidden + output dimensions of each projector.
    :param temperature: Temperature for the bidirectional InfoNCE loss.
    :param queue_length: Size of the per-rank queue of earlier L / ab
        projections used as extra negatives (the paper samples 16384
        negatives). ``0`` disables it, leaving only the in-batch/cross-GPU
        negatives.
    :param low_resolution: Adapt first conv for 32x32 inputs (CIFAR-style).
    :param pretrained: Load pretrained timm weights for the encoders.

    Example::

        model = CMC(encoder_name="resnet18", low_resolution=True)

        l_view = torch.randn(64, 1, 32, 32)  # from RGBToLabViews
        ab_view = torch.randn(64, 2, 32, 32)
        out = model(l_view, ab_view)
        out.loss.backward()

        # eval: one Lab image (L channel first, then ab), no loss
        model.eval()
        out = model(torch.cat([l_view, ab_view], dim=1))
        features = out.embedding  # [64, 2 * embed_dim]

    Called as ``model(batch, stage="fit")`` with a batch dict (as
    :class:`~stable_pretraining.Module` training/validation steps do), it runs
    :func:`~stable_pretraining.forward.cmc` and returns its output dict, so the
    class trains with :class:`~stable_pretraining.Manager`.
    """

    def __init__(
        self,
        encoder_name: Union[str, Tuple[nn.Module, nn.Module]] = "vit_small_patch16_224",
        projector_dims: Sequence[int] = (128,),
        temperature: float = 0.07,
        queue_length: int = 16384,
        low_resolution: bool = False,
        pretrained: bool = False,
    ):
        super().__init__()

        if isinstance(encoder_name, str):
            self.backbone_l, self.backbone_ab = (
                _timm_encoder(encoder_name, in_chans, low_resolution, pretrained)
                for in_chans in (1, 2)
            )
        elif isinstance(encoder_name, (tuple, list)) and len(encoder_name) == 2:
            self.backbone_l, self.backbone_ab = encoder_name
        else:
            raise TypeError(
                "encoder_name must be a timm model name or an "
                "(l_encoder, ab_encoder) pair: the L and ab views have 1 and 2 "
                "channels, so one module cannot encode both."
            )

        # Detect embedding dimension by running a tiny dummy input
        with torch.no_grad():
            embed_dim = self.backbone_l(torch.zeros(1, 1, 224, 224)).shape[-1]
        self.embed_dim = embed_dim

        self.projector_l = _build_projector(embed_dim, list(projector_dims))
        self.projector_ab = _build_projector(embed_dim, list(projector_dims))
        self.cmc_loss = CLIPLoss(temperature=temperature)

        projector_dim = list(projector_dims)[-1]
        if queue_length > 0:
            self.queue_l = UnsortedQueue(
                max_length=queue_length, shape=(projector_dim,)
            )
            self.queue_ab = UnsortedQueue(
                max_length=queue_length, shape=(projector_dim,)
            )

    def forward(
        self,
        view1: Union[torch.Tensor, dict],
        view2: Optional[torch.Tensor] = None,
        stage: Optional[str] = None,
    ) -> Union[CMCOutput, dict]:
        """Forward pass.

        :param view1: L view ``[B, 1, H, W]``; at eval (``view2=None``) a Lab
            image ``[B, 3, H, W]`` (L channel first, then ab), i.e. the two
            :class:`~stable_pretraining.data.transforms.RGBToLabViews` views
            concatenated on the channel dim. A batch dict runs
            :func:`~stable_pretraining.forward.cmc` instead.
        :param view2: ab view ``[B, 2, H, W]``. If ``None``, returns only the
            embedding (eval mode).
        :param stage: Stage passed to the forward function with a batch dict.
        :return: :class:`CMCOutput`, or the forward function's dict for a
            batch dict.
        """
        if isinstance(view1, dict):
            # OnlineProbe calls ``forward(batch, stage)`` positionally.
            if stage is None and isinstance(view2, str):
                stage = view2
            if stage is None:
                raise ValueError(
                    "A batch dict needs a stage, e.g. model(batch, stage='fit')."
                )
            return cmc_forward(self, view1, stage)

        if view2 is None:
            embedding = torch.cat(
                [self.backbone_l(view1[:, :1]), self.backbone_ab(view1[:, 1:])],
                dim=-1,
            )
            return CMCOutput(
                loss=torch.zeros((), device=embedding.device, dtype=embedding.dtype),
                embedding=embedding,
                projection=None,
            )

        h_l = self.backbone_l(view1)
        h_ab = self.backbone_ab(view2)
        z_l = self.projector_l(h_l)
        z_ab = self.projector_ab(h_ab)

        queue_l = getattr(self, "queue_l", None)
        queue_ab = getattr(self, "queue_ab", None)
        if queue_l is not None and queue_ab is not None:
            loss = _cmc_bidirectional_loss(
                self.cmc_loss,
                z_l,
                z_ab,
                queue_l.get().detach(),
                queue_ab.get().detach(),
            )
            if self.training:
                queue_l.append(z_l.detach())
                queue_ab.append(z_ab.detach())
        else:
            loss = _cmc_bidirectional_loss(self.cmc_loss, z_l, z_ab)

        return CMCOutput(
            loss=loss,
            embedding=torch.cat([h_l, h_ab], dim=-1),
            projection=torch.cat([z_l, z_ab], dim=0),
        )
