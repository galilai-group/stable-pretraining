"""Catalog entry for COSTAR."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="COSTAR",
    family="contrastive",
    summary=(
        "Contrasts two augmentations of every valid prefix of a longitudinal "
        "history with an online encoder, a prediction head and an EMA teacher, "
        "over the history and its covariate, treatment and outcome streams."
    ),
    citation=Citation(
        key="meng2023costar",
        short="Meng et al., 2023",
        url="https://arxiv.org/abs/2311.00886",
        bibtex="""@article{meng2023costar,
  title={{COSTAR}: Improved Temporal Counterfactual Estimation with Self-Supervised Learning},
  author={Meng, Chuizheng and Dong, Yihe and Ar{\\i}k, Sercan {\\"O}. and Liu, Yan and Pfister, Tomas},
  journal={arXiv preprint arXiv:2311.00886},
  year={2023}
}""",
    ),
    losses=("COSTARLoss",),
    callbacks=("TeacherStudentCallback",),
)
