"""Catalog entry for SFRIK."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="SFRIK",
    family="redundancy_reduction",
    summary=(
        "Matches two views on the unit sphere and pushes their distribution toward "
        "the uniform one with a rotation-invariant kernel MMD."
    ),
    citation=Citation(
        key="zheng2023sfrik",
        short="Zheng et al., 2023",
        url="https://arxiv.org/abs/2208.00789",
        bibtex=r"""@inproceedings{zheng2023sfrik,
  title={Self-supervised learning with rotation-invariant kernels},
  author={Zheng, L{\'e}on and Puy, Gilles and Riccietti, Elisa and P{\'e}rez, Patrick and Gribonval, R{\'e}mi},
  booktitle={International Conference on Learning Representations},
  year={2023}
}""",
    ),
    losses=("SFRIKLoss",),
)
