"""Catalog entry for I-JEPA."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="I-JEPA",
    family="masked_modeling",
    summary=(
        "Predicts the EMA target encoder's representations of masked image blocks "
        "from a visible context block with a lightweight transformer predictor."
    ),
    citation=Citation(
        key="assran2023self",
        short="Assran et al., 2023",
        url="https://arxiv.org/abs/2301.08243",
        bibtex="""@inproceedings{assran2023self,
  title={Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture},
  author={Assran, Mahmoud and Duval, Quentin and Misra, Ishan and Bojanowski, Piotr and Vincent, Pascal and Rabbat, Michael and LeCun, Yann and Ballas, Nicolas},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages={15619--15629},
  year={2023}
}""",
    ),
    callbacks=("TeacherStudentCallback",),
)
