"""Catalog entry for SimMIM."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="SimMIM",
    family="masked_modeling",
    summary=(
        "Encodes visible patches together with mask tokens and regresses the raw pixels of masked patches with a one-layer linear decoder and an L1 loss."
    ),
    citation=Citation(
        key="xie2022simmim",
        short="Xie et al., 2022",
        url="https://arxiv.org/abs/2111.09886",
        bibtex="""@inproceedings{xie2022simmim,
  title={{SimMIM}: A Simple Framework for Masked Image Modeling},
  author={Xie, Zhenda and Zhang, Zheng and Cao, Yue and Lin, Yutong and Bao, Jianmin and Yao, Zhuliang and Dai, Qi and Hu, Han},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2022}
}""",
    ),
)
