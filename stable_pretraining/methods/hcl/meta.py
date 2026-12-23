"""Catalog entry for HCL."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="HCL",
    family="contrastive",
    summary=(
        "SimCLR-style contrastive learning whose negatives are reweighted toward hard "
        "negatives, with the debiasing correction of Debiased Contrastive Learning."
    ),
    citation=Citation(
        key="robinson2021contrastive",
        short="Robinson et al., 2021",
        url="https://arxiv.org/abs/2010.04592",
        bibtex="""@inproceedings{robinson2021contrastive,
  title={Contrastive Learning with Hard Negative Samples},
  author={Robinson, Joshua and Chuang, Ching-Yao and Sra, Suvrit and Jegelka, Stefanie},
  booktitle={International Conference on Learning Representations},
  year={2021}
}""",
    ),
    losses=("HCLLoss",),
)
