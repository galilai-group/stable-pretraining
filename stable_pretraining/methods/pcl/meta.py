"""Catalog entry for PCL."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="PCL",
    family="contrastive",
    summary=(
        "Instance InfoNCE against a queue of momentum keys plus ProtoNCE against "
        "multi-resolution k-means prototypes refreshed during training."
    ),
    citation=Citation(
        key="li2021prototypical",
        short="Li et al., 2021",
        url="https://arxiv.org/abs/2005.04966",
        bibtex="""@inproceedings{li2021prototypical,
  title={Prototypical Contrastive Learning of Unsupervised Representations},
  author={Li, Junnan and Zhou, Pan and Xiong, Caiming and Hoi, Steven C. H.},
  booktitle={International Conference on Learning Representations},
  year={2021}
}""",
    ),
    losses=("ProtoNCELoss",),
    callbacks=("TeacherStudentCallback", "PCLClusteringCallback"),
)
