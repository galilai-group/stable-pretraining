"""Catalog entry for BEiT."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="BEiT",
    family="masked_modeling",
    summary=(
        "Replaces masked patches with a learnable token and predicts the discrete visual-token id of each masked patch given by an image tokenizer."
    ),
    citation=Citation(
        key="bao2022beit",
        short="Bao et al., 2022",
        url="https://arxiv.org/abs/2106.08254",
        bibtex="""@inproceedings{bao2022beit,
  title={{BEiT}: {BERT} Pre-Training of Image Transformers},
  author={Bao, Hangbo and Dong, Li and Piao, Songhao and Wei, Furu},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2022}
}""",
    ),
)
