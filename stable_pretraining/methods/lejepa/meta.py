"""Catalog entry for LeJEPA."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="LeJEPA",
    family="masked_modeling",
    summary=(
        "Multi-view invariance to the mean of the global views plus SIGReg, a sliced "
        "Epps-Pulley test that pushes embeddings toward an isotropic Gaussian."
    ),
    citation=Citation(
        key="balestriero2025lejepa",
        short="Balestriero & LeCun, 2025",
        url="https://arxiv.org/abs/2511.08544",
        bibtex="""@article{balestriero2025lejepa,
  title={{LeJEPA}: Provable and Scalable Self-Supervised Learning Without the Heuristics},
  author={Balestriero, Randall and LeCun, Yann},
  journal={arXiv preprint arXiv:2511.08544},
  year={2025}
}""",
    ),
)
