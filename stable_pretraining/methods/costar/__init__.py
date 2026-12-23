"""COSTAR: self-supervised pretraining for longitudinal histories.

Meng et al., "COSTAR: Improved Temporal Counterfactual Estimation with
Self-Supervised Learning", arXiv 2023. https://arxiv.org/abs/2311.00886

Example::

    import stable_pretraining as spt

    model = spt.methods.COSTAR(
        covariate_dim=25, treatment_dim=3, outcome_dim=2, static_dim=44
    )
"""

from .forward import costar
from .loss import COSTARLoss
from .method import COSTAR, COSTAROutput
from .modules import (
    COSTARAugmentation,
    COSTAREncoder,
    COSTARFeatureBlock,
    COSTARPooling,
    COSTARTemporalAttention,
    COSTARTemporalBlock,
    select_last_valid_representations,
)

__all__ = [
    "COSTAR",
    "COSTARAugmentation",
    "COSTAREncoder",
    "COSTARFeatureBlock",
    "COSTARLoss",
    "COSTAROutput",
    "COSTARPooling",
    "COSTARTemporalAttention",
    "COSTARTemporalBlock",
    "costar",
    "select_last_valid_representations",
]
