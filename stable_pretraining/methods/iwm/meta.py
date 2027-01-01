"""Catalog entry for IWM."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="IWM",
    family="masked_modeling",
    summary=(
        "Extends I-JEPA with an action-conditioned predictor that learns to apply "
        "photometric transformations in latent space."
    ),
    citation=Citation(
        key="garrido2024learning",
        short="Garrido et al., 2024",
        url="https://arxiv.org/abs/2403.00504",
        bibtex="""@article{garrido2024learning,
  title={Learning and Leveraging World Models in Visual Representation Learning},
  author={Garrido, Quentin and Assran, Mahmoud and Ballas, Nicolas and Bardes, Adrien and Najman, Laurent and LeCun, Yann},
  journal={arXiv preprint arXiv:2403.00504},
  year={2024}
}""",
    ),
    callbacks=("TeacherStudentCallback",),
)
