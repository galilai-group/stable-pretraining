"""Catalog entry for local Deep InfoMax."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="Local DIM (JSD)",
    family="contrastive",
    summary=(
        "Maximizes a Jensen-Shannon estimate of the mutual information between "
        "an image's global feature and every location of an intermediate "
        "feature map, with an optional adversarial prior on the global feature."
    ),
    citation=Citation(
        key="hjelm2019learningdeeprepresentationsmutual",
        short="Hjelm et al., 2019",
        url="https://arxiv.org/abs/1808.06670",
        bibtex="""@misc{hjelm2019learningdeeprepresentationsmutual,
      title={Learning deep representations by mutual information estimation and maximization},
      author={R Devon Hjelm and Alex Fedorov and Samuel Lavoie-Marchildon and Karan Grewal and Phil Bachman and Adam Trischler and Yoshua Bengio},
      year={2019},
      eprint={1808.06670},
      archivePrefix={arXiv},
      primaryClass={stat.ML},
      url={https://arxiv.org/abs/1808.06670},
}""",
    ),
    losses=("LocalDIMLoss", "DIMPriorLoss"),
)
