"""Catalog entry for VISReg."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="VISReg",
    family="masked_modeling",
    summary=(
        "Multi-view invariance plus a sliced regularizer matching sorted random "
        "projections to Gaussian quantiles, with explicit centering and unit-variance terms."
    ),
    citation=Citation(
        key="wu2026visreg",
        short="Wu et al., 2026",
        url="https://arxiv.org/abs/2606.02572",
        bibtex="""@article{wu2026visreg,
  title={{VISReg}: Variance-Invariance-Sketching Regularization for {JEPA} training},
  author={Wu, Haiyu and Balestriero, Randall and Levine, Morgan},
  journal={arXiv preprint arXiv:2606.02572},
  year={2026}
}""",
    ),
    losses=("VISRegLoss",),
)
