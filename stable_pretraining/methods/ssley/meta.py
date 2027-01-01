"""Catalog entry for SSL-EY."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="SSL-EY",
    family="redundancy_reduction",
    summary=(
        "Trains the centered projections of two views with the unconstrained "
        "stochastic CCA objective."
    ),
    citation=Citation(
        key="chapman2024unconstrained",
        short="Chapman et al., 2024",
        url="https://arxiv.org/abs/2310.01012",
        bibtex="""@inproceedings{chapman2024unconstrained,
  title={Unconstrained Stochastic {CCA}: Unifying Multiview and Self-Supervised Learning},
  author={Chapman, James and Wells, Lennie and Aguila, Ana Lawry},
  booktitle={International Conference on Learning Representations},
  year={2024},
  url={https://arxiv.org/abs/2310.01012}
}""",
    ),
    losses=("SSLEYLoss",),
)
