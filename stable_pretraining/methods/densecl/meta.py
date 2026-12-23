"""Catalog entry for DenseCL."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="DenseCL",
    family="contrastive",
    summary=(
        "MoCo v2-style global contrast combined with a dense per-location contrast "
        "between matched feature-map locations of two views."
    ),
    citation=Citation(
        key="wang2021dense",
        short="Wang et al., 2021",
        url="https://arxiv.org/abs/2011.09157",
        bibtex="""@inproceedings{wang2021dense,
  title={Dense Contrastive Learning for Self-Supervised Visual Pre-Training},
  author={Wang, Xinlong and Zhang, Rufeng and Shen, Chunhua and Kong, Tao and Li, Lei},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={3024--3033},
  year={2021}
}""",
    ),
    losses=("DenseCLLoss",),
    callbacks=("OnlineQueue",),
)
