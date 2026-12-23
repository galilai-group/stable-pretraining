"""Catalog entry for BYOL."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="BYOL",
    family="contrastive",
    summary=(
        "Trains an online network with a predictor to regress the projection of "
        "another view produced by an exponential-moving-average target network, "
        "without negative pairs."
    ),
    citation=Citation(
        key="grill2020bootstrap",
        short="Grill et al., 2020",
        url="https://arxiv.org/abs/2006.07733",
        bibtex=r"""@article{grill2020bootstrap,
  title={Bootstrap your own latent-a new approach to self-supervised learning},
  author={Grill, Jean-Bastien and Strub, Florian and Altch{\'e}, Florent and Tallec, Corentin and Richemond, Pierre and Buchatskaya, Elena and Doersch, Carl and Avila Pires, Bernardo and Guo, Zhaohan and Gheshlaghi Azar, Mohammad and others},
  journal={Advances in neural information processing systems},
  volume={33},
  pages={21271--21284},
  year={2020}
}""",
    ),
    losses=("BYOLLoss",),
    callbacks=("TeacherStudentCallback",),
)
