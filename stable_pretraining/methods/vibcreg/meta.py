"""Catalog entry for VIbCReg."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="VIbCReg",
    family="redundancy_reduction",
    summary=(
        "A VICReg variant that whitens the projector output with IterNorm and "
        "replaces the covariance penalty with a scale-invariant feature-decorrelation "
        "term."
    ),
    citation=Citation(
        key="lee2021vibcreg",
        short="Lee & Aune, 2021",
        url="https://arxiv.org/abs/2109.00783",
        bibtex="""@article{lee2021vibcreg,
  title={VIbCReg: Variance-Invariance-better-Covariance Regularization for Self-Supervised Learning on Time Series},
  author={Lee, Daesoo and Aune, Erlend},
  journal={arXiv preprint arXiv:2109.00783},
  year={2021}
}""",
    ),
    losses=("VIbCRegLoss",),
)
