"""Catalog entry for WMSE."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="WMSE",
    family="redundancy_reduction",
    summary=(
        "Whitens the batch of projections of both views jointly and minimizes the "
        "mean squared error between the normalized whitened projections of paired "
        "views."
    ),
    citation=Citation(
        key="ermolov2021whitening",
        short="Ermolov et al., 2021",
        url="https://arxiv.org/abs/2007.06346",
        bibtex="""@inproceedings{ermolov2021whitening,
  title={Whitening for Self-Supervised Representation Learning},
  author={Ermolov, Aleksandr and Siarohin, Aliaksandr and Sangineto, Enver and Sebe, Nicu},
  booktitle={International Conference on Machine Learning},
  pages={3015--3024},
  year={2021},
  organization={PMLR}
}""",
    ),
    losses=(),
)
