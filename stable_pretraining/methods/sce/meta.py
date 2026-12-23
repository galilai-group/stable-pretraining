"""Catalog entry for SCE."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="SCE",
    family="contrastive",
    summary=(
        "Soft contrastive learning whose target mixes the one-hot positive with the "
        "momentum teacher's relational similarities to a queue of past keys."
    ),
    citation=Citation(
        key="denize2023similarity",
        short="Denize et al., 2023",
        url="https://arxiv.org/abs/2111.14585",
        bibtex=r"""@inproceedings{denize2023similarity,
  title={Similarity Contrastive Estimation for Self-Supervised Soft Contrastive Learning},
  author={Denize, Julien and Rabarisoa, Jaonary and Orcesi, Astrid and H{\'e}rault, Romain and Canu, St{\'e}phane},
  booktitle={IEEE/CVF Winter Conference on Applications of Computer Vision},
  year={2023}
}""",
    ),
    losses=("SCELoss",),
    callbacks=("TeacherStudentCallback",),
)
