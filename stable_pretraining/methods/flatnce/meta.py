"""Catalog entry for FlatNCE."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="FlatNCE",
    family="contrastive",
    summary=(
        "SimCLR architecture trained with FlatNCE, a self-normalized contrastive "
        "objective that drops the positive from the partition function."
    ),
    citation=Citation(
        key="chen2021flatnce",
        short="Chen et al., 2021",
        url="https://arxiv.org/abs/2107.01152",
        bibtex="""@article{chen2021flatnce,
  title={Simpler, Faster, Stronger: Breaking The log-K Curse On Contrastive Learners With FlatNCE},
  author={Chen, Junya and Gan, Zhe and Li, Xuan and Guo, Qing and Chen, Liqun and Gao, Shuyang and Chung, Tagyoung and Xu, Yi and Zeng, Belinda and Lu, Wenlian and Li, Fan and Carin, Lawrence and Tao, Chenyang},
  journal={arXiv preprint arXiv:2107.01152},
  year={2021}
}""",
    ),
    losses=("FlatNCELoss",),
)
