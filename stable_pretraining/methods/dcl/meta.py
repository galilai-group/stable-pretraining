"""Catalog entry for DCL."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="DCL",
    family="contrastive",
    summary=(
        "Two-view contrastive learning whose loss denominator contains only negative "
        "pairs, removing the positive from the partition function."
    ),
    citation=Citation(
        key="yeh2022decoupled",
        short="Yeh et al., 2022",
        url="https://arxiv.org/abs/2110.06848",
        bibtex="""@inproceedings{yeh2022decoupled,
  title={Decoupled contrastive learning},
  author={Yeh, Chun-Hsiao and Hong, Cheng-Yao and Hsu, Yen-Chi and Liu, Tyng-Luh and Chen, Yubei and LeCun, Yann},
  booktitle={European Conference on Computer Vision},
  year={2022}
}""",
    ),
    losses=("DCLLoss",),
)
