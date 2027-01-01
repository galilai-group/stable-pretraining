"""Catalog entry for NEPA."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="NEPA",
    family="other",
    summary=(
        "A causal transformer over patch embeddings predicts the embedding of the next patch, trained with a negative cosine similarity against detached targets."
    ),
    citation=Citation(
        key="xu2025next",
        short="Xu et al., 2025",
        url="https://arxiv.org/abs/2512.16922",
        bibtex="""@article{xu2025next,
  title={Next-Embedding Prediction Makes Strong Vision Learners},
  author={Xu, Sihan and Ma, Ziqiao and Chai, Wenhao and Chen, Xuweiyi and Jin, Weiyang and Chai, Joyce and Xie, Saining and Yu, Stella X.},
  journal={arXiv preprint arXiv:2512.16922},
  year={2025}
}""",
    ),
)
