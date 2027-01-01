"""Catalog entry for CorInfoMax."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="CorInfoMax",
    family="redundancy_reduction",
    summary=(
        "Keeps two views of each image in agreement while maximizing the "
        "log-determinant of running covariance estimates of their projections."
    ),
    citation=Citation(
        key="ozsoy2022corinfomax",
        short="Ozsoy et al., 2022",
        url="https://arxiv.org/abs/2209.07999",
        bibtex=r"""@inproceedings{ozsoy2022corinfomax,
  title={Self-Supervised Learning with an Information Maximization Criterion},
  author={Ozsoy, Serdar and Hamdan, Shadi and Arik, Sercan {\"O}. and Yuret, Deniz and Erdogan, Alper T.},
  booktitle={Advances in Neural Information Processing Systems},
  volume={35},
  year={2022}
}""",
    ),
    losses=("CorInfoMaxLoss",),
)
