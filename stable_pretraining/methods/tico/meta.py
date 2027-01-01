"""Catalog entry for TiCO."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="TiCO",
    family="contrastive",
    summary=(
        "Maximizes the agreement of two views' unit-norm projections while "
        "penalizing their alignment with an exponential moving average of the "
        "projection covariance."
    ),
    citation=Citation(
        key="zhu2022tico",
        short="Zhu et al., 2022",
        url="https://arxiv.org/abs/2206.10698",
        bibtex="""@article{zhu2022tico,
  title={TiCo: Transformation Invariance and Covariance Contrast for Self-Supervised Visual Representation Learning},
  author={Zhu, Jiachen and Moraes, Rafael M. and Karakulak, Serkan and Sobol, Vlad and Canziani, Alfredo and LeCun, Yann},
  journal={arXiv preprint arXiv:2206.10698},
  year={2022}
}""",
    ),
)
