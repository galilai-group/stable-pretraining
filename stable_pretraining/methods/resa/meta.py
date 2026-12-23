"""Catalog entry for ReSA."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="ReSA",
    family="contrastive",
    summary=(
        "Contrastive learning against soft targets that Sinkhorn-Knopp builds from "
        "the similarities between student and EMA-teacher encoder features of a "
        "weakly augmented view."
    ),
    citation=Citation(
        key="weng2025clustering",
        short="Weng et al., 2025",
        url="https://arxiv.org/abs/2501.18452",
        bibtex="""@inproceedings{weng2025clustering,
  title={Clustering Properties of Self-Supervised Learning},
  author={Weng, Xi and An, Jianing and Ma, Xudong and Qi, Binhang and Luo, Jie and Yang, Xi and Dong, Jin Song and Huang, Lei},
  booktitle={International Conference on Machine Learning},
  year={2025}
}""",
    ),
    losses=("ReSALoss",),
    callbacks=("TeacherStudentCallback",),
)
