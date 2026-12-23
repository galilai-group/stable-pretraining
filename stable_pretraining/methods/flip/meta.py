"""Catalog entry for FLIP."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="FLIP",
    family="language_image",
    summary=(
        "Language-image contrastive pretraining that drops a large random fraction of "
        "image patches during training, making each step cheaper."
    ),
    citation=Citation(
        key="li2023scaling",
        short="Li et al., 2023",
        url="https://arxiv.org/abs/2212.00794",
        bibtex="""@inproceedings{li2023scaling,
  title={Scaling Language-Image Pre-training via Masking},
  author={Li, Yanghao and Fan, Haoqi and Hu, Ronghang and Feichtenhofer, Christoph and He, Kaiming},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2023}
}""",
    ),
    losses=("CLIPLoss",),
)
