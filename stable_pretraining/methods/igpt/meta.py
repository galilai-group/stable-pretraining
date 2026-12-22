"""Catalog entry for iGPT."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="iGPT",
    family="masked_modeling",
    summary=(
        "A causal ViT regresses the normalized pixels of the next patch in raster order (autoregressive image modeling in the style of AIM)."
    ),
    citation=Citation(
        key="elnouby2024scalable",
        short="El-Nouby et al., 2024",
        url="https://arxiv.org/abs/2401.08541",
        bibtex="""@inproceedings{elnouby2024scalable,
  title={Scalable Pre-training of Large Autoregressive Image Models},
  author={El-Nouby, Alaaeldin and Klein, Michal and Zhai, Shuangfei and Bautista, Miguel Angel and Toshev, Alexander and Shankar, Vaishaal and Susskind, Joshua M and Joulin, Armand},
  booktitle={International Conference on Machine Learning (ICML)},
  year={2024}
}""",
    ),
)
