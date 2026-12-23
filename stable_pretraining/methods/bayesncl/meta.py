"""Catalog entry for BayesNCL."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="BayesNCL",
    family="contrastive",
    summary=(
        "Contrastive learning on nonnegative, binary-gated projections, regularized by "
        "a Bernoulli KL penalty on the gate probabilities."
    ),
    citation=Citation(
        key="cui2026bayesncl",
        short="Cui et al., 2026",
        url="https://arxiv.org/abs/2605.28441",
        bibtex="""@article{cui2026bayesncl,
  title={Bayesian Gated Non-Negative Contrastive Learning},
  author={Cui, Peng and Zhang, Jiahao and Hu, Lijie},
  journal={arXiv preprint arXiv:2605.28441},
  year={2026}
}""",
    ),
    losses=("BayesNCLLoss",),
)
