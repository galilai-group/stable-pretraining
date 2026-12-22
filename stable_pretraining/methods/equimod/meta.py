"""Catalog entry for EquiMod."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="EquiMod",
    family="contrastive",
    summary=(
        "Adds to SimCLR an equivariance module that predicts each augmented "
        "view's embedding from the un-augmented image and the augmentation "
        "parameters, trained with a second NT-Xent loss."
    ),
    citation=Citation(
        key="devillers2023equimod",
        short="Devillers & Lefort, 2023",
        url="https://arxiv.org/abs/2211.01244",
        bibtex="""@inproceedings{devillers2023equimod,
  title={EquiMod: An Equivariance Module to Improve Self-Supervised Learning},
  author={Devillers, Alexandre and Lefort, Mathieu},
  booktitle={International Conference on Learning Representations},
  year={2023}
}""",
    ),
    losses=("NTXEntLoss",),
)
