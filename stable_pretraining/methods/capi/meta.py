"""Catalog entry for CAPI."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="CAPI",
    family="masked_modeling",
    summary=(
        "Masked image modeling that predicts, from visible patches, the online clusters "
        "of an EMA teacher's patch features."
    ),
    citation=Citation(
        key="darcet2025capi",
        short="Darcet et al., 2025",
        url="https://arxiv.org/abs/2502.08769",
        bibtex="""@article{darcet2025capi,
  title={Cluster and Predict Latent Patches for Improved Masked Image Modeling},
  author={Darcet, Timothée and Baldassarre, Federico and Oquab, Maxime and Mairal, Julien and Bojanowski, Piotr},
  journal={arXiv preprint arXiv:2502.08769},
  year={2025},
  url={https://arxiv.org/abs/2502.08769}
}""",
    ),
    losses=("CAPILoss",),
    callbacks=("CAPIEMA",),
)
