"""Catalog entry for Point-JEPA."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="Point-JEPA",
    family="other",
    summary=(
        "Joint-embedding predictive learning on XYZ point clouds: predicts EMA-teacher "
        "features of masked point patches from visible context patches."
    ),
    citation=Citation(
        key="saito2024pointjepa",
        short="Saito et al., 2024",
        url="https://arxiv.org/abs/2404.16432",
        bibtex="""@article{saito2024pointjepa,
  title={{Point-JEPA}: A Joint Embedding Predictive Architecture for Self-Supervised Learning on Point Cloud},
  author={Saito, Ayumu and Kudeshia, Prachi and Poovvancheri, Jiju},
  journal={arXiv preprint arXiv:2404.16432},
  year={2024},
  url={https://arxiv.org/abs/2404.16432}
}""",
    ),
    losses=(),
    callbacks=("TeacherStudentCallback",),
)
