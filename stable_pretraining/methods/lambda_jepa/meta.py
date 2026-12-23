"""Catalog entry for λ-JEPA."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="λ-JEPA",
    family="masked_modeling",
    summary=(
        "Multi-view invariance plus SACReg, a sliced Gaussian moment regularizer on "
        "the per-image view centers of the projections and backbone features."
    ),
    citation=Citation(
        key="demirel2026lambda",
        short="Demirel et al., 2026",
        url="https://arxiv.org/abs/2609.35288",
        bibtex=r"""@article{demirel2026lambda,
  title={$\lambda$-JEPA: Spectral Anti-Collapse Regularization for Self-Supervised Learning},
  author={Demirel, Berker and Dominé, Cl{\'e}mentine and Maiorca, Valentino and Fumero, Marco and Mondelli, Marco and Locatello, Francesco},
  journal={arXiv preprint arXiv:2609.35288},
  year={2026}
}""",
    ),
    losses=("SACRegLoss",),
    callbacks=("TeacherStudentCallback",),
)
