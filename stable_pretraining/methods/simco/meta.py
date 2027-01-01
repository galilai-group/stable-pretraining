"""Catalog entry for SimCo."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="SimCo",
    family="redundancy_reduction",
    summary=(
        "Two-view contrastive learning with dual temperatures, without a momentum "
        "encoder or queue."
    ),
    citation=Citation(
        key="zhang2022dual",
        short="Zhang et al., 2022",
        url="https://arxiv.org/abs/2203.17248",
        bibtex="""@inproceedings{zhang2022dual,
  title={Dual Temperature Helps Contrastive Learning Without Many Negative Samples: Towards Understanding and Simplifying MoCo},
  author={Zhang, Chaoning and Zhang, Kang and Pham, Trung X. and Niu, Axi and Qiao, Zhinan and Yoo, Chang D. and Kweon, In So},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2022}
}""",
    ),
    losses=("SimCoLoss",),
)
