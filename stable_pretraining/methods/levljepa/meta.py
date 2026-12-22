"""Catalog entry for LeVLJEPA."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="LeVLJEPA",
    family="language_image",
    summary=(
        "Vision-language pretraining without negatives: each modality predicts the "
        "other's embedding, with SIGReg keeping both embedding spaces Gaussian."
    ),
    citation=Citation(
        key="kuhn2026levljepa",
        short="Kuhn et al., 2026",
        url="https://arxiv.org/abs/2607.00784",
        bibtex="""@article{kuhn2026levljepa,
  title={LeVLJEPA: End-to-End Vision-Language Pretraining Without Negatives},
  author={Kuhn, Lukas and Serra, Giuseppe and Balestriero, Randall and Buettner, Florian},
  journal={arXiv preprint arXiv:2607.00784},
  year={2026}
}""",
    ),
    losses=("LeVLJEPALoss",),
)
