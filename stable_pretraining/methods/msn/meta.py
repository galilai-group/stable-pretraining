"""Catalog entry for MSN."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="MSN",
    family="self_distillation",
    summary=(
        "Matches the prototype assignment of a randomly masked view to the "
        "Sinkhorn-Knopp balanced assignment of an unmasked view from an EMA "
        "teacher, with mean-entropy maximisation."
    ),
    citation=Citation(
        key="assran2022masked",
        short="Assran et al., 2022",
        url="https://arxiv.org/abs/2204.07141",
        bibtex="""@inproceedings{assran2022masked,
  title={Masked Siamese Networks for Label-Efficient Learning},
  author={Assran, Mahmoud and Caron, Mathilde and Misra, Ishan and Bojanowski, Piotr and Bordes, Florian and Vincent, Pascal and Joulin, Armand and Rabbat, Michael and Ballas, Nicolas},
  booktitle={European Conference on Computer Vision (ECCV)},
  year={2022}
}""",
    ),
    callbacks=("TeacherStudentCallback",),
)
