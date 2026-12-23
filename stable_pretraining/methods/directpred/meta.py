"""Catalog entry for DirectPred."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="DirectPred",
    family="contrastive",
    summary=(
        "BYOL whose linear predictor is not learned but set in closed form from the "
        "eigendecomposition of a running correlation estimate of the online "
        "projections."
    ),
    citation=Citation(
        key="tian2021understanding",
        short="Tian et al., 2021",
        url="https://arxiv.org/abs/2102.06810",
        bibtex="""@inproceedings{tian2021understanding,
  title={Understanding self-supervised learning dynamics without contrastive pairs},
  author={Tian, Yuandong and Chen, Xinlei and Ganguli, Surya},
  booktitle={International Conference on Machine Learning},
  pages={10268--10278},
  year={2021}
}""",
    ),
    losses=("BYOLLoss",),
    callbacks=("TeacherStudentCallback",),
)
