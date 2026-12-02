"""Local Deep InfoMax (DIM) with the Jensen-Shannon estimator.

Self-supervised learning by maximizing the mutual information between the
global feature of an image and every location of an intermediate feature map
of the same image, with an optional adversarial prior on the global feature.

References:
    Hjelm et al. "Learning deep representations by mutual information
    estimation and maximization." ICLR 2019. https://arxiv.org/abs/1808.06670

Example::

    import stable_pretraining as spt

    model = spt.LocalDIM(
        encoder, local_layer="layer1", local_channels=128, global_dim=64
    )
    spt.Manager(trainer=trainer, module=model, data=data)()
"""

from typing import Optional, Sequence

import torch.nn as nn

from stable_pretraining import Module
from stable_pretraining.backbone import MLP, HiddenStateExtractor, LocalGlobalCritic
from stable_pretraining.forward import local_dim
from stable_pretraining.losses import DIMPriorLoss, LocalDIMLoss


class LocalDIM(Module):
    """Local Deep InfoMax (JSD) :cite:`hjelm2019learningdeeprepresentationsmutual`.

    Wires an encoder, a :class:`~stable_pretraining.backbone.LocalGlobalCritic`,
    :class:`~stable_pretraining.losses.LocalDIMLoss` and (optionally)
    :class:`~stable_pretraining.losses.DIMPriorLoss` into a
    :class:`~stable_pretraining.Module` whose forward is
    :func:`~stable_pretraining.forward.local_dim`. Batches are dicts with an
    ``"image"`` key (one un-augmented view per image) and an optional
    ``"label"`` key passed through for probes.

    Args:
        encoder: Network mapping images to ``[B, global_dim]`` global features.
        local_layer: Name of the ``encoder`` sub-module whose ``[B, C, H, W]``
            output is the local feature map.
        local_channels: Channels ``C`` of the local feature map.
        global_dim: Dimension of the global feature.
        embed_dim: Dimension of the critic's shared embedding space.
        prior_weight: Weight ``gamma`` of the prior matching term. ``0``
            disables it and no discriminator is built.
        prior_hidden_dims: Hidden sizes of the prior discriminator MLP.
        gradient_penalty: Weight of the discriminator gradient penalty.
        probe_layers: Extra ``encoder`` sub-modules to hook; their outputs are
            returned under their names for probes and callbacks.
        optim: Optimizer configuration, as for :class:`~stable_pretraining.Module`.
            ``None`` uses Adam(lr=1e-4, betas=(0.5, 0.999)) with a constant
            learning rate, as in the reference implementation.
        hparams: Hyperparameters to log, as for :class:`~stable_pretraining.Module`.

    Note:
        Only the local objective is implemented; the global DIM objective is
        not. Defaults follow the paper's DIM(L) setting (``gamma = 0.1``,
        Table 10 discriminator) and the reference implementation
        (https://github.com/rdevon/DIM). Negatives are the other images of the
        per-device batch, so under DDP the number of negatives depends on the
        per-device batch size, not the global one.

    Example::

        model = LocalDIM(
            encoder,
            local_layer="layer1",
            local_channels=128,
            global_dim=64,
            prior_weight=0.1,
        )
        out = model({"image": images}, stage="fit")
        out["loss"].backward()
    """

    def __init__(
        self,
        encoder: nn.Module,
        local_layer: str,
        local_channels: int,
        global_dim: int,
        embed_dim: int = 2048,
        prior_weight: float = 0.1,
        prior_hidden_dims: Sequence[int] = (1000, 200),
        gradient_penalty: float = 1.0,
        probe_layers: Sequence[str] = (),
        optim: Optional[dict] = None,
        hparams: Optional[dict] = None,
    ):
        if optim is None:
            optim = {
                "optimizer": {"type": "Adam", "lr": 1e-4, "betas": (0.5, 0.999)},
                "scheduler": {"type": "ConstantLR", "factor": 1.0},
                "interval": "epoch",
            }
        # ``Module.__init__`` must run before sub-modules can be assigned, so
        # they are built here and handed over as keyword attributes.
        components = {}
        if prior_weight > 0:
            components["prior_loss"] = DIMPriorLoss(
                MLP(global_dim, [*prior_hidden_dims, 1]),
                gradient_penalty=gradient_penalty,
            )
        hooked = list(dict.fromkeys([local_layer, *probe_layers]))
        super().__init__(
            forward=local_dim,
            hparams=hparams,
            backbone=HiddenStateExtractor(encoder, hooked),
            local_layer=local_layer,
            dim_critic=LocalGlobalCritic(local_channels, global_dim, embed_dim),
            dim_loss=LocalDIMLoss(),
            prior_weight=prior_weight,
            optim=optim,
            **components,
        )
