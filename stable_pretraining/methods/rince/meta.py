"""Catalog entry for RINCE."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="RINCE",
    family="contrastive",
    summary=(
        "SimCLR trained with Robust InfoNCE, a contrastive objective that is less "
        "sensitive to noisy (false) positive views."
    ),
    citation=Citation(
        key="chuang2022robust",
        short="Chuang et al., 2022",
        url="https://arxiv.org/abs/2201.04309",
        bibtex="""@inproceedings{chuang2022robust,
  title={Robust Contrastive Learning against Noisy Views},
  author={Chuang, Ching-Yao and Hjelm, R Devon and Wang, Xin and Vineet, Vibhav and Joshi, Neel and Torralba, Antonio and Jegelka, Stefanie and Song, Yale},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2022}
}""",
    ),
    losses=("RINCELoss",),
)
