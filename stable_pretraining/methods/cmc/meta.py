"""Catalog entry for CMC."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="CMC",
    family="contrastive",
    summary=(
        "Contrasts the luminance (L) and chrominance (ab) channels of CIE Lab "
        "images, each encoded by its own network, with a bidirectional InfoNCE "
        "loss and an optional memory bank of negatives."
    ),
    citation=Citation(
        key="tian2020contrastive",
        short="Tian et al., 2020",
        url="https://arxiv.org/abs/1906.05849",
        bibtex="""@inproceedings{tian2020contrastive,
  title={Contrastive multiview coding},
  author={Tian, Yonglong and Krishnan, Dilip and Isola, Phillip},
  booktitle={Computer Vision--ECCV 2020: 16th European Conference, Glasgow, UK, August 23--28, 2020, Proceedings, Part XI 16},
  pages={776--794},
  year={2020},
  organization={Springer}
}""",
    ),
    losses=("CLIPLoss",),
)
