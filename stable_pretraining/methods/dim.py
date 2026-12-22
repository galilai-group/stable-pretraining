"""Local Deep InfoMax (DIM) with the Jensen-Shannon estimator.

Self-supervised learning by maximizing the mutual information between the
global feature of an image and every location of an intermediate feature map
of the same image, with an optional adversarial prior on the global feature.

References:
    Hjelm et al. "Learning deep representations by mutual information
    estimation and maximization." ICLR 2019. https://arxiv.org/abs/1808.06670

Example::

    import stable_pretraining as spt

    model = spt.LocalDIM("resnet18", local_layer="layer3", low_resolution=True)
    spt.Manager(trainer=trainer, module=model, data=data)()
"""

from dataclasses import dataclass
from typing import Optional, Sequence, Union

import torch
import torch.nn as nn
from transformers.utils import ModelOutput

from stable_pretraining import Module
from stable_pretraining.backbone import (
    MLP,
    HiddenStateExtractor,
    LocalGlobalCritic,
    from_timm,
)
from stable_pretraining.forward import local_dim
from stable_pretraining.losses import DIMPriorLoss, LocalDIMLoss


@dataclass
class LocalDIMOutput(ModelOutput):
    """Output from LocalDIM forward pass.

    :ivar loss: Local DIM loss plus the prior terms (0 in eval mode)
    :ivar embedding: Global features [B, D]
    :ivar local_features: Local feature map [B, C, H, W] of ``local_layer``
    """

    loss: torch.Tensor = None
    embedding: torch.Tensor = None
    local_features: Optional[torch.Tensor] = None


class LocalDIM(Module):
    """Local Deep InfoMax (JSD) :cite:`hjelm2019learningdeeprepresentationsmutual`.

    Architecture:
        - **Encoder**: any network whose ``local_layer`` sub-module outputs a
          ``[B, C, H, W]`` feature map and whose output is a ``[B, D]``
          global feature (a ViT has no such feature map, hence the ResNet
          default)
        - **Critic**: :class:`~stable_pretraining.backbone.LocalGlobalCritic`
          (encode-and-dot-product)
        - **Loss**: :class:`~stable_pretraining.losses.LocalDIMLoss` plus,
          if ``prior_weight > 0``,
          :class:`~stable_pretraining.losses.DIMPriorLoss`

    A single un-augmented view per image is used: negatives pair the global
    feature with the local maps of the other images in the batch.

    :param encoder_name: timm model name or a pre-built ``nn.Module``.
    :param local_layer: Name of the encoder sub-module whose ``[B, C, H, W]``
        output is the local feature map.
    :param critic_dim: Dimension of the critic's shared embedding space
        (2048, as in the reference implementation). ``self.embed_dim`` is the
        encoder's global feature dimension, as in the other method classes.
    :param prior_weight: Weight ``gamma`` of the prior matching term (0.1, the
        paper's DIM(L) setting). ``0`` disables it and builds no discriminator.
    :param prior_hidden_dims: Hidden sizes of the prior discriminator MLP
        (``(1000, 200)``, Table 10 of the paper).
    :param gradient_penalty: Weight of the discriminator gradient penalty.
    :param probe_layers: Extra encoder sub-modules to hook; with a batch dict
        their outputs are returned under their names for probes.
    :param local_channels: Channels ``C`` of the local feature map. ``None``
        infers it with a dummy forward pass.
    :param global_dim: Dimension ``D`` of the global feature. ``None`` infers it
        with a dummy forward pass.
    :param low_resolution: Adapt the first conv for 32x32 inputs (string
        ``encoder_name`` only); the dummy pass then uses 32x32 inputs.
    :param pretrained: Load pretrained timm weights for the encoder.

    Note:
        Only the local objective is implemented; the global DIM objective is
        not. The default optimizer is Adam(lr=1e-4, betas=(0.5, 0.999)) with
        a constant learning rate, as in the reference implementation
        (https://github.com/rdevon/DIM); override it by assigning
        ``model.optim``. Negatives are the other images of the per-device
        batch, so under DDP the number of negatives depends on the
        per-device batch size, not the global one.

    Example::

        model = LocalDIM("resnet18", local_layer="layer3", low_resolution=True)
        out = model(images)  # train mode: LocalDIMOutput with the loss
        out.loss.backward()

        model.eval()
        features = model(images).embedding  # eval: no loss
    """

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "resnet18",
        local_layer: str = "layer3",
        critic_dim: int = 2048,
        prior_weight: float = 0.1,
        prior_hidden_dims: Sequence[int] = (1000, 200),
        gradient_penalty: float = 1.0,
        probe_layers: Sequence[str] = (),
        local_channels: Optional[int] = None,
        global_dim: Optional[int] = None,
        low_resolution: bool = False,
        pretrained: bool = False,
    ):
        super().__init__()

        if isinstance(encoder_name, str):
            encoder = from_timm(
                encoder_name,
                num_classes=0,
                low_resolution=low_resolution,
                pretrained=pretrained,
            )
        else:
            encoder = encoder_name

        hooked = list(dict.fromkeys([local_layer, *probe_layers]))
        self.backbone = HiddenStateExtractor(encoder, hooked)
        self.local_layer = local_layer

        if local_channels is None or global_dim is None:
            local_channels, global_dim = self._infer_dims(
                32 if low_resolution else 224, local_channels, global_dim
            )
        self.embed_dim = self.global_dim = global_dim

        self.dim_critic = LocalGlobalCritic(local_channels, global_dim, critic_dim)
        self.dim_loss = LocalDIMLoss()
        self.prior_weight = prior_weight
        if prior_weight > 0:
            self.prior_loss = DIMPriorLoss(
                MLP(global_dim, [*prior_hidden_dims, 1]),
                gradient_penalty=gradient_penalty,
            )
        self.optim = {
            "optimizer": {"type": "Adam", "lr": 1e-4, "betas": (0.5, 0.999)},
            "scheduler": {"type": "ConstantLR", "factor": 1.0},
            "interval": "epoch",
        }

    def _infer_dims(
        self, size: int, local_channels: Optional[int], global_dim: Optional[int]
    ) -> tuple[int, int]:
        """Read the local channels and global dimension off a dummy forward pass."""
        encoder = self.backbone.backbone
        was_training = encoder.training
        encoder.eval()  # no BatchNorm statistics update, batch of 1 allowed
        try:
            with torch.no_grad():
                out = self.backbone(torch.zeros(1, 3, size, size))
        except RuntimeError as err:
            raise ValueError(
                f"Could not infer the feature sizes with a [1, 3, {size}, {size}] "
                "dummy input; pass local_channels and global_dim explicitly."
            ) from err
        finally:
            encoder.train(was_training)
        local_map = out.hidden_states[self.local_layer]
        if local_map.ndim != 4 or out.last_hidden_state.ndim != 2:
            raise ValueError(
                f"'{self.local_layer}' must output [B, C, H, W] and the encoder "
                f"[B, D]; got {tuple(local_map.shape)} and "
                f"{tuple(out.last_hidden_state.shape)}."
            )
        return (
            local_channels if local_channels is not None else local_map.shape[1],
            global_dim if global_dim is not None else out.last_hidden_state.shape[1],
        )

    def forward(
        self,
        images: Union[torch.Tensor, dict],
        stage: Optional[str] = None,
    ) -> Union[LocalDIMOutput, dict]:
        """Run local DIM on a batch of images, or on a batch dict with a stage.

        Called as ``model(batch, stage="fit")``, the way
        :class:`~stable_pretraining.Module` training and validation steps call
        it, it runs :func:`~stable_pretraining.forward.local_dim` on the batch
        dict and returns its output dict, so the class trains with
        :class:`~stable_pretraining.Manager`. The stage may also be passed
        positionally, ``model(batch, "fit")``, as
        :class:`~stable_pretraining.callbacks.OnlineProbe` does. Called on an
        image tensor, it returns a :class:`LocalDIMOutput`: with the loss in
        training mode, with a zero loss in eval mode.

        :param images: Images ``[B, C, H, W]`` or a batch dict with ``"image"``.
        :param stage: Stage name, required with a batch dict.
        :return: :class:`LocalDIMOutput` (or the forward function's dict for a
            batch dict).
        """
        if isinstance(images, dict):
            if stage is None:
                raise ValueError(
                    "A batch dict needs a stage, e.g. model(batch, stage='fit')."
                )
            return local_dim(self, images, stage)

        features = self.backbone(images)
        embedding = features.last_hidden_state
        local_features = features.hidden_states[self.local_layer]
        if not self.training:
            return LocalDIMOutput(
                loss=torch.zeros((), device=embedding.device, dtype=embedding.dtype),
                embedding=embedding,
                local_features=local_features,
            )

        loss = self.dim_loss(self.dim_critic(local_features, embedding))
        if self.prior_weight > 0:
            prior = self.prior_loss(embedding)
            loss = loss + self.prior_weight * prior["encoder"] + prior["discriminator"]
        return LocalDIMOutput(
            loss=loss, embedding=embedding, local_features=local_features
        )
