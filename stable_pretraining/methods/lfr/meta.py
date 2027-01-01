"""Catalog entry for LFR."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="LFR",
    family="redundancy_reduction",
    summary=(
        "Learns from a single unaugmented view by predicting the outputs of frozen "
        "random projectors under a batch-wise Barlow Twins loss."
    ),
    citation=Citation(
        key="sui2024lfr",
        short="Sui et al., 2024",
        url="https://arxiv.org/abs/2310.07756",
        bibtex="""@inproceedings{sui2024lfr,
  title={Self-supervised Representation Learning From Random Data Projectors},
  author={Sui, Yi and Wu, Tongzi and Cresswell, Jesse C. and Wu, Ga and Stein, George and Huang, Xiao Shi and Zhang, Xiaochen and Volkovs, Maksims},
  booktitle={International Conference on Learning Representations},
  year={2024}
}""",
    ),
    losses=("BatchwiseBarlowTwinsLoss",),
)
