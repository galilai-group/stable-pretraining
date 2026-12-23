"""Catalog entry for ADNCE."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="ADNCE",
    family="contrastive",
    summary=(
        "SimCLR-style contrastive learning in which each negative is reweighted by a "
        "detached Gaussian function of its cosine similarity."
    ),
    citation=Citation(
        key="wu2023adnce",
        short="Wu et al., 2023",
        url="https://arxiv.org/abs/2310.11048",
        bibtex="""@inproceedings{wu2023adnce,
  title={Understanding Contrastive Learning via Distributionally Robust Optimization},
  author={Wu, Junkang and Chen, Jiawei and Wu, Jiancan and Shi, Wentao and Wang, Xiang and He, Xiangnan},
  booktitle={Advances in Neural Information Processing Systems},
  year={2023},
  url={https://arxiv.org/abs/2310.11048}
}""",
    ),
    losses=("ADNCELoss",),
)
