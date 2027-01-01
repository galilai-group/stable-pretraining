"""Catalog entry for RC-aux."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="RC-aux",
    family="world_model",
    summary=(
        "Adds a budget-conditioned reachability objective to multi-horizon latent "
        "prediction so that latent world models become plannable."
    ),
    citation=Citation(
        key="li2026rcaux",
        short="Li et al., 2026",
        url="https://arxiv.org/abs/2605.07278",
        bibtex="""@inproceedings{li2026rcaux,
  title={Predictive but Not Plannable: {RC}-aux for Latent World Models},
  author={Li, Wenyuan and Li, Guang and Maeda, Keisuke and Ogawa, Takahiro and Haseyama, Miki},
  booktitle={Advances in Neural Information Processing Systems},
  year={2026},
  eprint={2605.07278},
  archivePrefix={arXiv}
}""",
    ),
    losses=("RCauxLoss",),
)
