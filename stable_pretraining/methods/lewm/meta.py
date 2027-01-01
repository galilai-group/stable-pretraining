"""Catalog entry for LeWM."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="LeWM",
    family="world_model",
    summary=(
        "Action-conditioned JEPA world model trained end to end from pixels with "
        "latent prediction MSE plus SIGReg."
    ),
    citation=Citation(
        key="maes2026lewm",
        short="Maes et al., 2026",
        url="https://arxiv.org/abs/2603.19312",
        bibtex="""@article{maes2026lewm,
  title={LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels},
  author={Maes, Lucas and Le Lidec, Quentin and Scieur, Damien and LeCun, Yann and Balestriero, Randall},
  journal={arXiv preprint arXiv:2603.19312},
  year={2026}
}""",
    ),
    losses=("LeWMLoss",),
    notice="components/LICENSE",
)
