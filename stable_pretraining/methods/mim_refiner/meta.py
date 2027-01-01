"""Catalog entry for MIMRefiner."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="MIMRefiner",
    family="masked_modeling",
    summary=(
        "Refines a pretrained masked-image-modeling encoder with iBOT-style "
        "self-distillation (DINO on the CLS token plus masked patch distillation)."
    ),
    citation=Citation(
        key="alkin2025mimrefiner",
        short="Alkin et al., 2025",
        url="https://arxiv.org/abs/2402.10093",
        bibtex="""@inproceedings{alkin2025mimrefiner,
  title={{MIM}-Refiner: A Contrastive Learning Boost from Intermediate Pre-Trained Representations},
  author={Alkin, Benedikt and Miklautz, Lukas and Hochreiter, Sepp and Brandstetter, Johannes},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2025}
}""",
    ),
    losses=("DINOv1Loss", "iBOTPatchLoss"),
    callbacks=("TeacherStudentCallback",),
)
