"""PMSN: The Hidden Uniform Cluster Prior in Self-Supervised Learning.

Assran et al., ICLR 2023. https://arxiv.org/abs/2210.07277

Example::

    import stable_pretraining as spt

    model = spt.methods.PMSN(prior="power_law", tau=0.25)
"""

from .method import PMSN, PMSNOutput, power_law_prior, uniform_prior

__all__ = ["PMSN", "PMSNOutput", "power_law_prior", "uniform_prior"]
