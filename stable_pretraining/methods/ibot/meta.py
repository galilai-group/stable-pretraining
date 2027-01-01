"""Catalog entry for iBOT."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="iBOT",
    family="self_distillation",
    summary=(
        "Combines DINO's CLS self-distillation with masked patch "
        "self-distillation against an online EMA teacher tokenizer."
    ),
    citation=Citation(
        key="zhou2022ibot",
        short="Zhou et al., 2022",
        url="https://arxiv.org/abs/2111.07832",
        bibtex="""@inproceedings{zhou2022ibot,
  title={{iBOT}: Image {BERT} Pre-Training with Online Tokenizer},
  author={Zhou, Jinghao and Wei, Chen and Wang, Huiyu and Shen, Wei and Xie, Cihang and Yuille, Alan and Kong, Tao},
  booktitle={International Conference on Learning Representations},
  year={2022}
}""",
    ),
    losses=("DINOv1Loss", "iBOTPatchLoss"),
    callbacks=("TeacherStudentCallback",),
)
