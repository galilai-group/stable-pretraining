"""Catalog entry for Data2Vec."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="Data2Vec",
    family="self_distillation",
    summary=(
        "A student encoding a masked image regresses, at masked positions, the average of the top blocks' outputs of an EMA teacher seeing the full image."
    ),
    citation=Citation(
        key="baevski2022data2vec",
        short="Baevski et al., 2022",
        url="https://arxiv.org/abs/2202.03555",
        bibtex="""@inproceedings{baevski2022data2vec,
  title={data2vec: A General Framework for Self-supervised Learning in Speech, Vision and Language},
  author={Baevski, Alexei and Hsu, Wei-Ning and Xu, Qiantong and Babu, Arun and Gu, Jiatao and Auli, Michael},
  booktitle={International Conference on Machine Learning (ICML)},
  year={2022}
}""",
    ),
    callbacks=("TeacherStudentCallback",),
)
