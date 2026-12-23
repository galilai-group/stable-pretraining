"""Catalog entry for MMCR."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="MMCR",
    family="redundancy_reduction",
    summary=(
        "Maximizes the nuclear norm of the matrix of per-sample centroids of the "
        "L2-normalized projections of two or more views."
    ),
    citation=Citation(
        key="yerxa2023learning",
        short="Yerxa et al., 2023",
        url="https://arxiv.org/abs/2303.03307",
        bibtex="""@inproceedings{yerxa2023learning,
  title={Learning Efficient Coding of Natural Images with Maximum Manifold Capacity Representations},
  author={Yerxa, Thomas and Kuang, Yilun and Simoncelli, Eero and Chung, SueYeon},
  booktitle={Advances in Neural Information Processing Systems},
  year={2023}
}""",
    ),
    losses=("MMCRLoss",),
)
