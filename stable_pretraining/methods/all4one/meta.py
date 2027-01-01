"""Catalog entry for All4One."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="All4One",
    family="contrastive",
    summary=(
        "Combines neighbour contrast, a self-attention centroid contrast over "
        "retrieved neighbours, and feature-wise redundancy reduction with momentum "
        "teachers."
    ),
    citation=Citation(
        key="estepa2023all4one",
        short="Estepa et al., 2023",
        url="https://arxiv.org/abs/2303.09417",
        bibtex="""@inproceedings{estepa2023all4one,
  title={All4One: Symbiotic Neighbour Contrastive Learning via Self-Attention and Redundancy Reduction},
  author={Estepa, Imanol G. and Sarasua, Ignacio and Nagarajan, Bhalaji and Radeva, Petia},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision},
  pages={16243--16253},
  year={2023}
}""",
    ),
    losses=("All4OneLoss",),
    callbacks=("TeacherStudentCallback",),
)
