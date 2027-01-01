"""Catalog entry for CPLearn."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="CPLearn",
    family="self_distillation",
    summary=(
        "Projects features onto a frozen dictionary of random bipolar codes and "
        "trains with code-assignment invariance plus uniform-prior matching."
    ),
    citation=Citation(
        key="sansone2025collapse",
        short="Sansone et al., 2025",
        url="https://arxiv.org/abs/2410.04959",
        bibtex="""@inproceedings{sansone2025collapse,
  title={Collapse-Proof Non-Contrastive Self-Supervised Learning},
  author={Sansone, Emanuele and Lebailly, Tim and Tuytelaars, Tinne},
  booktitle={International Conference on Machine Learning},
  pages={52833--52860},
  year={2025},
  organization={PMLR}
}""",
    ),
    losses=("CPLearnLoss",),
)
