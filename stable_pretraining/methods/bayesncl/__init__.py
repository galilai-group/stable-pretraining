"""BayesNCL: Bayesian Gated Non-Negative Contrastive Learning.

Cui et al., arXiv 2026. https://arxiv.org/abs/2605.28441

Example::

    import stable_pretraining as spt

    model = spt.methods.BayesNCL(encoder_name="resnet18", low_resolution=True)
"""

from .forward import bayesncl
from .loss import BayesNCLLoss
from .method import BayesNCL, BayesNCLOutput

__all__ = ["BayesNCL", "BayesNCLLoss", "BayesNCLOutput", "bayesncl"]
