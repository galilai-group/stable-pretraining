"""Catalog entry for SimSiam."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="SimSiam",
    family="contrastive",
    summary=(
        "Siamese network whose predictor regresses the stop-gradient projection of "
        "the other view under a negative cosine similarity, with no negatives and no "
        "momentum encoder."
    ),
    citation=Citation(
        key="chen2021exploring",
        short="Chen & He, 2021",
        url="https://arxiv.org/abs/2011.10566",
        bibtex="""@inproceedings{chen2021exploring,
  title={Exploring simple siamese representation learning},
  author={Chen, Xinlei and He, Kaiming},
  booktitle={Proceedings of the IEEE/CVF conference on computer vision and pattern recognition},
  pages={15750--15758},
  year={2021}
}""",
    ),
    losses=(),
)
