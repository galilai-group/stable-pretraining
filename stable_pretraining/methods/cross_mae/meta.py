"""Catalog entry for CrossMAE."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="CrossMAE",
    family="masked_modeling",
    summary=(
        "A masked autoencoder whose decoder reconstructs a subset of masked patches by cross-attending from mask queries to the visible encoder tokens only."
    ),
    citation=Citation(
        key="fu2025rethinking",
        short="Fu et al., 2025",
        url="https://arxiv.org/abs/2401.14391",
        bibtex="""@article{fu2025rethinking,
  title={Rethinking Patch Dependence for Masked Autoencoders},
  author={Fu, Letian and Lian, Long and Wang, Renhao and Shi, Baifeng and Wang, Xudong and Yala, Adam and Darrell, Trevor and Efros, Alexei A. and Goldberg, Ken},
  journal={Transactions on Machine Learning Research (TMLR)},
  year={2025}
}""",
    ),
)
