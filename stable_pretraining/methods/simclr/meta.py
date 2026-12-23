"""Catalog entry for SimCLR."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="SimCLR",
    family="contrastive",
    summary=(
        "Maximizes agreement between two augmented views of each image with the "
        "NT-Xent contrastive loss over a projection head."
    ),
    citation=Citation(
        key="chen2020simple",
        short="Chen et al., 2020",
        url="https://arxiv.org/abs/2002.05709",
        bibtex="""@inproceedings{chen2020simple,
  title={A simple framework for contrastive learning of visual representations},
  author={Chen, Ting and Kornblith, Simon and Norouzi, Mohammad and Hinton, Geoffrey},
  booktitle={International conference on machine learning},
  pages={1597--1607},
  year={2020},
  organization={PMLR}
}""",
    ),
    losses=("NTXEntLoss",),
)
