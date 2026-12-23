"""Catalog entry for MoCov3."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="MoCov3",
    family="contrastive",
    summary=(
        "Symmetric InfoNCE between a predictor on the online encoder and the momentum "
        "encoder's projection of the other view, without a memory queue."
    ),
    citation=Citation(
        key="chen2021empirical",
        short="Chen et al., 2021",
        url="https://arxiv.org/abs/2104.02057",
        bibtex="""@inproceedings{chen2021empirical,
  title={An Empirical Study of Training Self-Supervised Vision Transformers},
  author={Chen, Xinlei and Xie, Saining and He, Kaiming},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision},
  year={2021}
}""",
    ),
    losses=(),
    callbacks=("TeacherStudentCallback",),
)
