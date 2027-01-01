"""Catalog entry for SigLIP."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="SigLIP",
    family="language_image",
    summary=(
        "Language-image pretraining that scores every image-text pair in the batch as "
        "an independent binary classification with a sigmoid loss."
    ),
    citation=Citation(
        key="zhai2023sigmoid",
        short="Zhai et al., 2023",
        url="https://arxiv.org/abs/2303.15343",
        bibtex="""@inproceedings{zhai2023sigmoid,
  title={Sigmoid loss for language image pre-training},
  author={Zhai, Xiaohua and Mustafa, Basil and Kolesnikov, Alexander and Beyer, Lucas},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision},
  pages={11975--11986},
  year={2023}
}""",
    ),
    losses=("SigLIPLoss",),
)
