"""Catalog entry for RotNet."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="RotNet",
    family="other",
    summary=(
        "Learns features by classifying which of four rotations (0, 90, 180, 270 "
        "degrees) was applied to each image."
    ),
    citation=Citation(
        key="gidaris2018unsupervised",
        short="Gidaris et al., 2018",
        url="https://arxiv.org/abs/1803.07728",
        bibtex="""@inproceedings{gidaris2018unsupervised,
  title={Unsupervised Representation Learning by Predicting Image Rotations},
  author={Gidaris, Spyros and Singh, Praveer and Komodakis, Nikos},
  booktitle={International Conference on Learning Representations},
  year={2018}
}""",
    ),
    losses=(),
)
