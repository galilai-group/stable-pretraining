"""Catalog entry for MaskFeat."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="MaskFeat",
    family="masked_modeling",
    summary=(
        "Predicts Histograms of Oriented Gradients (HOG) features of the masked patches instead of their raw pixels."
    ),
    citation=Citation(
        key="wei2022masked",
        short="Wei et al., 2022",
        url="https://arxiv.org/abs/2112.09133",
        bibtex="""@inproceedings{wei2022masked,
  title={Masked Feature Prediction for Self-Supervised Visual Pre-Training},
  author={Wei, Chen and Fan, Haoqi and Xie, Saining and Wu, Chao-Yuan and Yuille, Alan and Feichtenhofer, Christoph},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2022}
}""",
    ),
)
