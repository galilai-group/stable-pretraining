"""Catalog entry for SALT."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="SALT",
    family="masked_modeling",
    summary=(
        "Trains a student and predictor to regress the latents of a frozen "
        "pixel-reconstruction teacher at masked positions."
    ),
    citation=Citation(
        key="li2025rethinking",
        short="Li et al., 2025",
        url="https://arxiv.org/abs/2509.24317",
        bibtex="""@article{li2025rethinking,
  title={Rethinking {JEPA}: Compute-Efficient Video {SSL} with Frozen Teachers},
  author={Li, Xianhang and Huang, Chen and Li, Chun-Liang and Malach, Eran and Susskind, Josh and Thilak, Vimal and Littwin, Etai},
  journal={arXiv preprint arXiv:2509.24317},
  year={2025}
}""",
    ),
)
