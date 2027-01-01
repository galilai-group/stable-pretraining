"""DIET: Datum IndEx as Target.

Balestriero. "Unsupervised Learning on a DIET: Datum IndEx as Target Free of
Self-Supervision, Reconstruction, Projector Head." 2023. https://arxiv.org/abs/2302.10260

Example::

    import stable_pretraining as spt

    model = spt.methods.DIET("resnet18", num_samples=50_000, low_resolution=True)
    out = model(images, sample_idx)  # images and their dataset indices
    out.loss.backward()
"""

from .forward import diet
from .method import DIET, DIETOutput

__all__ = ["DIET", "DIETOutput", "diet"]
