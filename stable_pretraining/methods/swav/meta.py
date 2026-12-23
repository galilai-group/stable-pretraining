"""Catalog entry for SwAV."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="SwAV",
    family="self_distillation",
    summary=(
        "Online clustering: each view predicts the Sinkhorn-Knopp balanced "
        "prototype assignment of the other views, with multi-crop."
    ),
    citation=Citation(
        key="caron2020unsupervised",
        short="Caron et al., 2020",
        url="https://arxiv.org/abs/2006.09882",
        bibtex="""@article{caron2020unsupervised,
  title={Unsupervised learning of visual features by contrasting cluster assignments},
  author={Caron, Mathilde and Misra, Ishan and Mairal, Julien and Goyal, Priya and Bojanowski, Piotr and Joulin, Armand},
  journal={Advances in neural information processing systems},
  volume={33},
  pages={9912--9924},
  year={2020}
}""",
    ),
    losses=("SwAVLoss",),
)
