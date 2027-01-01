"""MSF: Mean Shift for Self-Supervised Learning.

Koohpayegani, Tejankar, Pirsiavash, ICCV 2021. https://arxiv.org/abs/2105.07269

Example::

    import stable_pretraining as spt

    model = spt.methods.MSF(encoder_name="resnet18", low_resolution=True, topk=5)
"""

from .forward import msf
from .loss import MSFLoss
from .method import MSF, MSFOutput

__all__ = ["MSF", "MSFLoss", "MSFOutput", "msf"]
