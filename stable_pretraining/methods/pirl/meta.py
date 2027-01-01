"""Catalog entry for PIRL."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="PIRL",
    family="contrastive",
    summary=(
        "Learns representations invariant to a jigsaw shuffle of the image by "
        "matching the jigsaw's projection to the image's against a memory bank "
        "of image projections."
    ),
    citation=Citation(
        key="misra2020self",
        short="Misra & van der Maaten, 2020",
        url="https://arxiv.org/abs/1912.01991",
        bibtex="""@inproceedings{misra2020self,
  title={Self-Supervised Learning of Pretext-Invariant Representations},
  author={Misra, Ishan and van der Maaten, Laurens},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages={6707--6717},
  year={2020}
}""",
    ),
)
