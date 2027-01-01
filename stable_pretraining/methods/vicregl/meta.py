"""Catalog entry for VICRegL."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="VICRegL",
    family="redundancy_reduction",
    summary=(
        "Combines the VICReg objective on global features with a VICReg term on "
        "nearest-neighbour matched local (patch) features of the two views."
    ),
    citation=Citation(
        key="bardes2022vicregl",
        short="Bardes et al., 2022",
        url="https://arxiv.org/abs/2210.01571",
        bibtex="""@inproceedings{bardes2022vicregl,
  title={{VICRegL}: Self-Supervised Learning of Local Visual Features},
  author={Bardes, Adrien and Ponce, Jean and LeCun, Yann},
  booktitle={Advances in Neural Information Processing Systems},
  volume={35},
  year={2022}
}""",
    ),
    losses=("VICRegLoss",),
)
