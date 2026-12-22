"""Catalog entry for CMAE."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="CMAE",
    family="masked_modeling",
    summary=(
        "Adds to masked pixel reconstruction a contrastive term that aligns the masked student view with an EMA teacher's embedding of a second view."
    ),
    citation=Citation(
        key="huang2023contrastive",
        short="Huang et al., 2023",
        url="https://arxiv.org/abs/2207.13532",
        bibtex="""@article{huang2023contrastive,
  title={Contrastive Masked Autoencoders are Stronger Vision Learners},
  author={Huang, Zhicheng and Jin, Xiaojie and Lu, Chengze and Hou, Qibin and Cheng, Ming-Ming and Fu, Dongmei and Shen, Xiaohui and Feng, Jiashi},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence},
  year={2023},
  doi={10.1109/TPAMI.2023.3336525}
}""",
    ),
    callbacks=("TeacherStudentCallback",),
)
