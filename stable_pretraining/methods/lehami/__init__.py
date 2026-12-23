"""LeHami: Symplectic Latent Dynamics Toward Long-Horizon Rollouts in World Models.

Yalovetzky, Balestriero & LeCun, 2026. https://arxiv.org/abs/2610.15267

Example::

    import stable_pretraining as spt

    model = spt.methods.LeHami("resnet18", projector_dims=(2048, 32), action_dim=1)
"""

from .forward import lehami
from .loss import LeHamiLoss
from .method import LeHami, LeHamiOutput
from .modules import (  # noqa: F401  (public module path, not re-exported)
    CAUSAL_WINDOW,
    CENTERED_HALFWIDTH,
    SeparableHamiltonianFlow,
    causal_momentum,
    centered_momentum,
)

__all__ = ["LeHami", "LeHamiLoss", "LeHamiOutput", "lehami"]
