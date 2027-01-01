"""Catalog entry for TS2Vec."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="TS2Vec",
    family="other",
    summary=(
        "Time-series representation learning by hierarchical instance and temporal "
        "contrast between two overlapping random crops of each series."
    ),
    citation=Citation(
        key="yue2022ts2vec",
        short="Yue et al., 2022",
        url="https://arxiv.org/abs/2106.10466",
        bibtex="""@inproceedings{yue2022ts2vec,
  title={TS2Vec: Towards Universal Representation of Time Series},
  author={Yue, Zhihan and Wang, Yujing and Duan, Juanyong and Yang, Tianmeng and Huang, Congrui and Tong, Yunhai and Xu, Bixiong},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2022}
}""",
    ),
    losses=("TS2VecLoss",),
    callbacks=("TS2VecAveraging",),
)
