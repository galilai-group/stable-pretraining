"""Catalog entry for DINO."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="DINO",
    family="self_distillation",
    summary=(
        "Distills an EMA teacher's centered, sharpened prototype distribution on "
        "global crops into a student that sees global and local crops."
    ),
    citation=Citation(
        key="caron2021emerging",
        short="Caron et al., 2021",
        url="https://arxiv.org/abs/2104.14294",
        bibtex="""@inproceedings{caron2021emerging,
  title={Emerging properties in self-supervised vision transformers},
  author={Caron, Mathilde and Touvron, Hugo and Misra, Ishan and J{\\'e}gou, Herv{\\'e} and Mairal, Julien and Bojanowski, Piotr and Joulin, Armand},
  booktitle={Proceedings of the IEEE/CVF international conference on computer vision},
  pages={9650--9660},
  year={2021}
}""",
    ),
    losses=("DINOv1Loss",),
    callbacks=("TeacherStudentCallback",),
)
