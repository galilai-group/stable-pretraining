"""Catalog entry for TWIST."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="TWIST",
    family="self_distillation",
    summary=(
        "Classifies two views into latent classes and makes their class distributions "
        "consistent, sharp and diverse across the batch."
    ),
    citation=Citation(
        key="wang2021self",
        short="Wang et al., 2021",
        url="https://arxiv.org/abs/2110.07402",
        bibtex="""@article{wang2021self,
  title={Self-supervised learning by estimating twin class distributions},
  author={Wang, Feng and Kong, Tao and Zhang, Rufeng and Liu, Huaping and Li, Hang},
  journal={arXiv preprint arXiv:2110.07402},
  year={2021}
}""",
    ),
    losses=("TWISTLoss",),
)
