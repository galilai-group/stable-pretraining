"""Catalog entry for PMSN."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="PMSN",
    family="self_distillation",
    summary=(
        "MSN with the mean-entropy term replaced by a KL divergence to an "
        "arbitrary (by default power-law) prior over prototypes."
    ),
    citation=Citation(
        key="assran2023hidden",
        short="Assran et al., 2023",
        url="https://arxiv.org/abs/2210.07277",
        bibtex="""@inproceedings{assran2023hidden,
  title={The Hidden Uniform Cluster Prior in Self-Supervised Learning},
  author={Assran, Mahmoud and Balestriero, Randall and Duval, Quentin and Bordes, Florian and Misra, Ishan and Bojanowski, Piotr and Vincent, Pascal and Rabbat, Michael and Ballas, Nicolas},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2023}
}""",
    ),
    callbacks=("TeacherStudentCallback",),
)
