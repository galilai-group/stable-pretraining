"""Catalog entry for LeHami."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="LeHami",
    family="world_model",
    summary=(
        "JEPA world model whose predictor is a learned separable Hamiltonian "
        "integrated with an exactly symplectic leapfrog step."
    ),
    citation=Citation(
        key="yalovetzky2026lehami",
        short="Yalovetzky et al., 2026",
        url="https://arxiv.org/abs/2610.15267",
        bibtex="""@article{yalovetzky2026lehami,
  title={{LeHami}: Symplectic Latent Dynamics Toward Long-Horizon Rollouts in World Models},
  author={Yalovetzky, Romina and Balestriero, Randall and LeCun, Yann},
  journal={arXiv preprint arXiv:2610.15267},
  year={2026}
}""",
    ),
    losses=("LeHamiLoss",),
    notice="NOTICE",
)
