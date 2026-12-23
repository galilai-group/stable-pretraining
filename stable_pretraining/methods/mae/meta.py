"""Catalog entry for MAE."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="MAE",
    family="masked_modeling",
    summary=(
        "Masks a large random subset of patches, encodes only the visible ones and reconstructs the missing pixels with a lightweight decoder."
    ),
    citation=Citation(
        key="he2022masked",
        short="He et al., 2022",
        url="https://arxiv.org/abs/2111.06377",
        bibtex="""@inproceedings{he2022masked,
  title={Masked Autoencoders Are Scalable Vision Learners},
  author={He, Kaiming and Chen, Xinlei and Xie, Saining and Li, Yanghao and Doll{\\'a}r, Piotr and Girshick, Ross},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2022}
}""",
    ),
    losses=("MAELoss",),
)
