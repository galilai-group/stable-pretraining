"""Catalog entry for VICReg."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="VICReg",
    family="redundancy_reduction",
    summary=(
        "Regularizes the projections of two views with an invariance (MSE) term, a "
        "per-dimension variance hinge and a covariance decorrelation penalty."
    ),
    citation=Citation(
        key="bardes2021vicreg",
        short="Bardes et al., 2022",
        url="https://arxiv.org/abs/2105.04906",
        bibtex="""@inproceedings{bardes2021vicreg,
  title={{VICReg}: Variance-Invariance-Covariance Regularization for Self-Supervised Learning},
  author={Bardes, Adrien and Ponce, Jean and LeCun, Yann},
  booktitle={International Conference on Learning Representations},
  year={2022}
}""",
    ),
    losses=("VICRegLoss",),
)
