"""Catalog entry for DINOv3."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="DINOv3",
    family="self_distillation",
    summary=(
        "DINOv2-style CLS and masked-patch self-distillation with Sinkhorn-Knopp "
        "targets, plus register tokens and a KoLeo spreading penalty."
    ),
    citation=Citation(
        key="simeoni2025dinov3",
        short="Siméoni et al., 2025",
        url="https://arxiv.org/abs/2508.10104",
        bibtex="""@article{simeoni2025dinov3,
  title={{DINOv3}},
  author={Sim{\\'e}oni, Oriane and Vo, Huy V. and Seitzer, Maximilian and Baldassarre, Federico and Oquab, Maxime and Jose, Cijo and Khalidov, Vasil and Szafraniec, Marc and Yi, Seungeun and Ramamonjisoa, Micha{\\"e}l and Massa, Francisco and Haziza, Daniel and Wehrstedt, Luca and Wang, Jianyuan and Darcet, Timoth{\\'e}e and Moutakanni, Th{\\'e}o and Sentana, Leonel and Roberts, Claire and Vedaldi, Andrea and Tolan, Jamie and Brandt, John and Couprie, Camille and Mairal, Julien and J{\\'e}gou, Herv{\\'e} and Labatut, Patrick and Bojanowski, Piotr},
  journal={arXiv preprint arXiv:2508.10104},
  year={2025}
}""",
    ),
    losses=("DINOv2Loss",),
    callbacks=("TeacherStudentCallback",),
)
