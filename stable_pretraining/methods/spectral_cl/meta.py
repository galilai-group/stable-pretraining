"""Catalog entry for SpectralCL."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="SpectralCL",
    family="contrastive",
    summary=(
        "Contrastive learning with the spectral contrastive loss, which pulls positive "
        "pairs together and pushes squared inner products of independent pairs to zero."
    ),
    citation=Citation(
        key="haochen2021provable",
        short="HaoChen et al., 2021",
        url="https://arxiv.org/abs/2106.04156",
        bibtex="""@inproceedings{haochen2021provable,
  title={Provable Guarantees for Self-Supervised Deep Learning with Spectral Contrastive Loss},
  author={HaoChen, Jeff Z. and Wei, Colin and Gaidon, Adrien and Ma, Tengyu},
  booktitle={Advances in Neural Information Processing Systems},
  volume={34},
  pages={5000--5011},
  year={2021}
}""",
    ),
    losses=("SpectralContrastiveLoss",),
)
