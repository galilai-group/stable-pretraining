"""Catalog entry for MEC."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="MEC",
    family="contrastive",
    summary=(
        "BYOL-style online and EMA target networks trained to maximize the coding "
        "length of the cross-view correlation, a Taylor-series estimate of the "
        "representation entropy."
    ),
    citation=Citation(
        key="liu2022self",
        short="Liu et al., 2022",
        url="https://arxiv.org/abs/2210.11464",
        bibtex="""@article{liu2022self,
  title={Self-supervised learning via maximum entropy coding},
  author={Liu, Xin and Wang, Zhongdao and Li, Ya-Li and Wang, Shengjin},
  journal={Advances in neural information processing systems},
  volume={35},
  pages={34091--34105},
  year={2022}
}""",
    ),
    losses=("MECLoss",),
    callbacks=("TeacherStudentCallback",),
)
