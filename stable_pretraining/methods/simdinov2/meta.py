"""Catalog entry for SimDINOv2."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="SimDINOv2",
    family="self_distillation",
    summary=(
        "Simplifies DINOv2 by replacing prototypes, centering and Sinkhorn-Knopp "
        "with cosine self-distillation, a coding-rate expansion term and cosine "
        "masked-patch prediction."
    ),
    citation=Citation(
        key="wu2025simplifying",
        short="Wu et al., 2025",
        url="https://arxiv.org/abs/2502.10385",
        bibtex="""@article{wu2025simplifying,
  title={Simplifying {DINO} via Coding Rate Regularization},
  author={Wu, Ziyang and Zhang, Jingyuan and Pai, Druv and Wang, XuDong and Singh, Chandan and Yang, Jianwei and Gao, Jianfeng and Ma, Yi},
  journal={arXiv preprint arXiv:2502.10385},
  year={2025}
}""",
    ),
    losses=("SimDINOv2Loss",),
    callbacks=("TeacherStudentCallback",),
)
