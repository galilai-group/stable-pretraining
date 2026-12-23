"""Catalog entry for FroSSL."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="FroSSL",
    family="redundancy_reduction",
    summary=(
        "Minimizes the log squared Frobenius norm of each view's trace-normalized "
        "Gram matrix and pulls every view toward the mean view."
    ),
    citation=Citation(
        key="skean2024frossl",
        short="Skean et al., 2024",
        url="https://arxiv.org/abs/2310.02903",
        bibtex="""@inproceedings{skean2024frossl,
  title={FroSSL: Frobenius Norm Minimization for Efficient Multiview Self-Supervised Learning},
  author={Skean, Oscar and Dhakal, Aayush and Jacobs, Nathan and Giraldo, Luis Gonzalo Sanchez},
  booktitle={European Conference on Computer Vision},
  year={2024}
}""",
    ),
    losses=("FroSSLLoss",),
)
