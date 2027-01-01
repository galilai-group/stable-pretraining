"""Catalog entry for MoCov2."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="MoCov2",
    family="contrastive",
    summary=(
        "Contrasts a query from the online encoder with its momentum-encoder key "
        "against a FIFO queue of past keys (InfoNCE), with the MoCo v2 MLP head."
    ),
    citation=Citation(
        key="chen2020improved",
        short="Chen et al., 2020",
        url="https://arxiv.org/abs/2003.04297",
        bibtex="""@article{chen2020improved,
  title={Improved Baselines with Momentum Contrastive Learning},
  author={Chen, Xinlei and Fan, Haoqi and Girshick, Ross and He, Kaiming},
  journal={arXiv preprint arXiv:2003.04297},
  year={2020}
}""",
    ),
    losses=(),
    callbacks=("TeacherStudentCallback",),
)
