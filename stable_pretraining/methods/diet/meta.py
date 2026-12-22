"""Catalog entry for DIET."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="DIET",
    family="other",
    summary=(
        "Treats every training image as its own class and predicts its dataset index "
        "with a linear classifier and a label-smoothed cross-entropy."
    ),
    citation=Citation(
        key="balestriero2023unsupervised",
        short="Balestriero, 2023",
        url="https://arxiv.org/abs/2302.10260",
        bibtex="""@article{balestriero2023unsupervised,
  title={Unsupervised Learning on a {DIET}: Datum {IndEx} as Target Free of Self-Supervision, Reconstruction, Projector Head},
  author={Balestriero, Randall},
  journal={arXiv preprint arXiv:2302.10260},
  year={2023}
}""",
    ),
    losses=(),
)
