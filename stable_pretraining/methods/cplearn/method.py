"""CPLearn: Collapse-Proof Non-Contrastive Self-Supervised Learning.

Projects backbone features onto a frozen dictionary of random bipolar codes
(hyperdimensional computing) and trains with an invariance term plus a
uniform-prior matching term. The paper shows that the minima of this
objective avoid representation, cluster, dimensional and intracluster
collapse without stop-gradient, momentum encoder, predictor or explicit
clustering, and that larger dictionaries yield decorrelated and clustered
embeddings.

The paper leaves several details ambiguous or contradicts itself, and the
official code differs from it in places. Each choice is documented where it
is made: ``epsilon`` and ``activation`` in :class:`CPLearnProjector`, the
prior term, symmetrization and multi-GPU batch mean in
:class:`~stable_pretraining.losses.CPLearnLoss`. Defaults follow the official
code, which produced the reported results.

References:
    Sansone, E., Lebailly, T., Tuytelaars, T. "Collapse-Proof
    Non-Contrastive Self-Supervised Learning." ICML 2025
    (PMLR 267:52833-52860).
    https://arxiv.org/abs/2410.04959
    Official code: https://github.com/emsansone/CPLearn
"""

from typing import Optional, Union

import torch
import torch.nn as nn

from stable_pretraining.backbone import from_timm
from stable_pretraining.methods._base import Method, MethodOutput

from .forward import cplearn
from .loss import CPLearnLoss
from .meta import META
from .modules import CPLearnProjector

__all__ = ["CPLearn", "CPLearnOutput"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
CPLearnOutput = MethodOutput


class CPLearn(Method):
    """CPLearn: collapse-proof non-contrastive SSL :cite:`sansone2025collapse`.

    The projector and loss defaults follow the official ResNet-18 CIFAR-10
    recipe (Appendix L): ``f = 2048``, ``c = 16384``, ``beta = 1``. See
    :class:`CPLearnProjector` and :class:`~stable_pretraining.losses.CPLearnLoss`
    for how each option relates to the paper.

    Called on a batch dict with a stage, ``forward(batch, stage)`` runs
    :func:`stable_pretraining.forward.cplearn`, so the class trains with
    ``spt.Manager`` like any ``spt.Module``. Called on image tensors,
    ``forward(view1, view2)`` runs the same function and returns a
    :class:`~stable_pretraining.methods.MethodOutput`; with ``view2=None`` it
    only embeds ``view1``.

    Note:
        The prior term uses the batch mean, so with ``n`` samples per batch
        and hard assignments it cannot go below ``log c - log n``; with the
        paper's batch of 64 and ``c = 16384`` training sits on that bound. In
        CIFAR-10 ablations a batch of 256 with ``dictionary_size=2048``
        trained clearly better than the paper's setting (see
        ``benchmarks/cifar10/cplearn-resnet18.py``).

    :param encoder_name: timm model name or pre-built ``nn.Module``.
    :param projector_dim: Embedding dimension ``f`` of the projector.
    :param dictionary_size: Number of frozen codes ``c``.
    :param beta: Weight of the invariance term.
    :param activation: Projector activation, ``"tanh"`` or ``"l2"``.
    :param epsilon: Probability of non-assigned codes at the optimum.
    :param prior: ``"reverse_kl"`` or ``"ce"`` prior-matching term.
    :param symmetric: Average the loss over both view orders.
    :param gather_distributed: Compute the prior batch mean over all ranks.
    :param codes_seed: Seed for the code dictionary (None uses the global RNG).
    :param low_resolution: Adapt first conv for low-res input.
    :param pretrained: Load pretrained timm weights.
    """

    forward_fn = cplearn
    meta = META

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_dim: int = 2048,
        dictionary_size: int = 16384,
        beta: float = 1.0,
        activation: str = "tanh",
        epsilon: float = 1e-8,
        prior: str = "reverse_kl",
        symmetric: bool = True,
        gather_distributed: bool = False,
        codes_seed: Optional[int] = None,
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

        self.projector = CPLearnProjector(
            embed_dim,
            projector_dim=projector_dim,
            dictionary_size=dictionary_size,
            activation=activation,
            epsilon=epsilon,
            seed=codes_seed,
        )
        self.cplearn_loss = CPLearnLoss(
            beta=beta,
            prior=prior,
            symmetric=symmetric,
            gather_distributed=gather_distributed,
        )
