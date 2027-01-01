"""Catalog entry for Barlow Twins."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="Barlow Twins",
    family="redundancy_reduction",
    summary=(
        "Drives the cross-correlation matrix between the projected embeddings of "
        "two augmented views toward the identity."
    ),
    citation=Citation(
        key="zbontar2021barlow",
        short="Zbontar et al., 2021",
        url="https://arxiv.org/abs/2103.03230",
        bibtex=r"""@inproceedings{zbontar2021barlow,
  title={Barlow twins: Self-supervised learning via redundancy reduction},
  author={Zbontar, Jure and Jing, Li and Misra, Ishan and LeCun, Yann and Deny, St{\'e}phane},
  booktitle={International conference on machine learning},
  pages={12310--12320},
  year={2021},
  organization={PMLR}
}""",
    ),
    losses=("BarlowTwinsLoss",),
)
