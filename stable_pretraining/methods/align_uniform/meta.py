"""Catalog entry for Alignment & Uniformity."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="Alignment & Uniformity",
    family="contrastive",
    summary=(
        "Two-view learning that aligns positive pairs and spreads normalized "
        "projections uniformly over the hypersphere."
    ),
    citation=Citation(
        key="wang2020understanding",
        short="Wang & Isola, 2020",
        url="https://arxiv.org/abs/2005.10242",
        bibtex="""@inproceedings{wang2020understanding,
  title={Understanding contrastive representation learning through alignment and uniformity on the hypersphere},
  author={Wang, Tongzhou and Isola, Phillip},
  booktitle={International Conference on Machine Learning},
  pages={9929--9939},
  year={2020}
}""",
    ),
    losses=("AlignUniformLoss",),
)
