"""Catalog entry for DINOv2."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="DINOv2",
    family="self_distillation",
    summary=(
        "Combines DINO's CLS self-distillation with iBOT's masked-patch "
        "self-distillation, both with Sinkhorn-Knopp balanced teacher targets."
    ),
    citation=Citation(
        key="oquab2024dinov2",
        short="Oquab et al., 2024",
        url="https://arxiv.org/abs/2304.07193",
        bibtex="""@article{oquab2024dinov2,
  title={{DINOv2}: Learning Robust Visual Features without Supervision},
  author={Oquab, Maxime and Darcet, Timoth{\\'e}e and Moutakanni, Th{\\'e}o and Vo, Huy and Szafraniec, Marc and Khalidov, Vasil and Fernandez, Pierre and Haziza, Daniel and Massa, Francisco and El-Nouby, Alaaeldin and Assran, Mahmoud and Ballas, Nicolas and Galuba, Wojciech and Howes, Russell and Huang, Po-Yao and Li, Shang-Wen and Misra, Ishan and Rabbat, Michael and Sharma, Vasu and Synnaeve, Gabriel and Xu, Hu and Jegou, Herv{\\'e} and Mairal, Julien and Labatut, Patrick and Joulin, Armand and Bojanowski, Piotr},
  journal={Transactions on Machine Learning Research},
  year={2024}
}""",
    ),
    losses=("DINOv2Loss", "iBOTPatchLoss"),
    callbacks=("TeacherStudentCallback",),
)
