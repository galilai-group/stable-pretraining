"""data2vec: A General Framework for Self-supervised Learning in Speech, Vision and Language.

Baevski et al., ICML 2022. https://arxiv.org/abs/2202.03555

Example::

    import stable_pretraining as spt

    model = spt.methods.Data2Vec(encoder_name="vit_small_patch16_224", top_k_blocks=6)
"""

from .forward import _BlockHook  # noqa: F401  (legacy path)
from .forward import data2vec
from .method import Data2Vec, Data2VecOutput

__all__ = ["Data2Vec", "Data2VecOutput", "data2vec"]
