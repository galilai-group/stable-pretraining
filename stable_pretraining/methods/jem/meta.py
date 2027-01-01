"""Catalog entry for JEM."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="JEM",
    family="self_distillation",
    summary=(
        "Patch-level self-distillation that aligns student and EMA-teacher patch "
        "distributions on aligned crops, with global and structural regularizers "
        "against collapse."
    ),
    citation=Citation(
        key="seitzer2026scalable",
        short="Seitzer et al., 2026",
        url="https://arxiv.org/abs/2610.10013",
        bibtex=r"""@article{seitzer2026scalable,
  title={Scalable Patch-Level Self-Supervised Learning},
  author={Seitzer, Maximilian and Trivigno, Gabriele and Vobeck{\'y}, Anton{\'i}n and Yi, Seungeun and Oquab, Maxime and Vo, Huy V. and Sim{\'e}oni, Oriane and Bojanowski, Piotr},
  journal={arXiv preprint arXiv:2610.10013},
  year={2026}
}""",
    ),
    losses=("JEMLoss",),
    callbacks=("TeacherStudentCallback",),
)
