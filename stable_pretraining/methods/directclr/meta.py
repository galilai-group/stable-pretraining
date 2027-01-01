"""Catalog entry for DirectCLR."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="DirectCLR",
    family="contrastive",
    summary=(
        "Applies a symmetric InfoNCE loss directly to a fixed subset of the "
        "leading backbone feature coordinates, without a trainable projector."
    ),
    citation=Citation(
        key="jing2022understanding",
        short="Jing et al., 2022",
        url="https://arxiv.org/abs/2110.09348",
        bibtex="""@inproceedings{jing2022understanding,
  title={Understanding Dimensional Collapse in Contrastive Self-supervised Learning},
  author={Jing, Li and Vincent, Pascal and LeCun, Yann and Tian, Yuandong},
  booktitle={International Conference on Learning Representations},
  year={2022}
}""",
    ),
    losses=("CLIPLoss",),
)
