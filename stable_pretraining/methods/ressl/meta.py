"""Catalog entry for ReSSL."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="ReSSL",
    family="self_distillation",
    summary=(
        "Trains a student on a strong view to match a momentum teacher's sharper "
        "similarity distribution over a queue of teacher projections."
    ),
    citation=Citation(
        key="zheng2021ressl",
        short="Zheng et al., 2021",
        url="https://arxiv.org/abs/2107.09282",
        bibtex="""@inproceedings{zheng2021ressl,
  title={{ReSSL}: Relational Self-Supervised Learning with Weak Augmentation},
  author={Zheng, Mingkai and You, Shan and Wang, Fei and Qian, Chen and Zhang, Changshui and Wang, Xiaogang and Xu, Chang},
  booktitle={Advances in Neural Information Processing Systems},
  volume={34},
  year={2021}
}""",
    ),
    losses=("ReSSLLoss",),
    callbacks=("TeacherStudentCallback",),
)
