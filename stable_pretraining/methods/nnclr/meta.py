"""Catalog entry for NNCLR."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="NNCLR",
    family="contrastive",
    summary=(
        "Contrastive learning whose positive is the nearest neighbour of the other "
        "view's projection in a queue of past projections."
    ),
    citation=Citation(
        key="dwibedi2021little",
        short="Dwibedi et al., 2021",
        url="https://arxiv.org/abs/2104.14548",
        bibtex="""@inproceedings{dwibedi2021little,
  title={With a little help from my friends: Nearest-neighbor contrastive learning of visual representations},
  author={Dwibedi, Debidatta and Aytar, Yusuf and Tompson, Jonathan and Sermanet, Pierre and Zisserman, Andrew},
  booktitle={Proceedings of the IEEE/CVF international conference on computer vision},
  pages={9588--9597},
  year={2021}
}""",
    ),
    losses=("NTXEntLoss",),
    callbacks=("OnlineQueue",),
)
