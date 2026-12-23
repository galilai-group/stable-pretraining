"""Catalog entry for MSF."""

from stable_pretraining.methods._base import Citation, MethodMeta

META = MethodMeta(
    name="MSF",
    family="contrastive",
    summary=(
        "BYOL-style prediction of a momentum target, pulled toward the mean of the "
        "target's nearest neighbours in a memory bank of past targets."
    ),
    citation=Citation(
        key="koohpayegani2021mean",
        short="Koohpayegani et al., 2021",
        url="https://arxiv.org/abs/2105.07269",
        bibtex="""@inproceedings{koohpayegani2021mean,
  title={Mean Shift for Self-Supervised Learning},
  author={Koohpayegani, Soroush Abbasi and Tejankar, Ajinkya and Pirsiavash, Hamed},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision},
  year={2021}
}""",
    ),
    losses=("MSFLoss",),
    callbacks=("TeacherStudentCallback",),
)
