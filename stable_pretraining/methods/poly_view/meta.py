"""Catalog entry for Poly-View."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="Poly-View",
    family="contrastive",
    summary=(
        "Generalizes two-view contrastive learning to M views per sample, contrasting "
        "all views of the same instance jointly."
    ),
    citation=Citation(
        key="shidani2024polyview",
        short="Shidani et al., 2024",
        url="https://arxiv.org/abs/2403.05490",
        bibtex="""@inproceedings{shidani2024polyview,
  title={Poly-View Contrastive Learning},
  author={Shidani, Amitis and Hjelm, Devon and Ramapuram, Jason and Webb, Russ and Dhekane, Eeshan Gunesh and Busbridge, Dan},
  booktitle={International Conference on Learning Representations},
  year={2024}
}""",
    ),
    losses=("PVCLoss", "SufficientStatisticsLoss"),
)
