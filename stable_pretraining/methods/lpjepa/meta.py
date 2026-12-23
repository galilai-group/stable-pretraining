"""Catalog entry for Rectified LpJEPA."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="Rectified LpJEPA",
    family="redundancy_reduction",
    summary=(
        "Aligns the rectified projections of two views and matches their distribution "
        "to a rectified generalized Gaussian with a sliced Wasserstein regularizer "
        "(RDMReg)."
    ),
    citation=Citation(
        key="kuang2026rectified",
        short="Kuang et al., 2026",
        url="https://arxiv.org/abs/2602.01456",
        bibtex="""@article{kuang2026rectified,
  title={Rectified {LpJEPA}: Joint-Embedding Predictive Architectures with Sparse and Maximum-Entropy Representations},
  author={Kuang, Yilun and Dagade, Yash and Rudner, Tim G. J. and Balestriero, Randall and LeCun, Yann},
  journal={arXiv preprint arXiv:2602.01456},
  year={2026}
}""",
    ),
    losses=("RDMReg", "SlicedWassersteinDistance"),
)
