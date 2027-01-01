"""TS2Vec: Towards Universal Representation of Time Series.

Yue et al., AAAI 2022. https://arxiv.org/abs/2106.10466

Example::

    import stable_pretraining as spt

    model = spt.methods.TS2Vec(input_dims=1)  # batches: {"series": [B, T, C]}
    out = model(torch.randn(8, 100, 1))
    out.loss.backward()
"""

from .callbacks import TS2VecAveraging
from .forward import ts2vec
from .loss import TS2VecLoss
from .method import TS2Vec, TS2VecOutput

__all__ = ["TS2Vec", "TS2VecAveraging", "TS2VecLoss", "TS2VecOutput", "ts2vec"]
