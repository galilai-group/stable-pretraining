"""Catalog entry for Sub-JEPA."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="Sub-JEPA",
    family="world_model",
    summary=(
        "Action-conditioned latent world model regularized toward a Gaussian with "
        "Epps-Pulley statistics in frozen random subspaces."
    ),
    citation=Citation(
        key="zhao2026subjepa",
        short="Zhao et al., 2026",
        url="https://arxiv.org/abs/2605.09241",
        bibtex="""@article{zhao2026subjepa,
  title={Sub-{JEPA}: Subspace Gaussian Regularization for Stable End-to-End World Models},
  author={Zhao, Kai and Nie, Dongliang and Lin, Yuchen and Luo, Zhehan and Gu, Yixiao and Fan, Deng-Ping and Zeng, Dan},
  journal={arXiv preprint arXiv:2605.09241},
  year={2026}
}""",
    ),
    losses=("SubJEPALoss",),
)
