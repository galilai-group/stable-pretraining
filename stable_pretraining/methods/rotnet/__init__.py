"""RotNet: Unsupervised Representation Learning by Predicting Image Rotations.

Gidaris, Singh and Komodakis, ICLR 2018. https://arxiv.org/abs/1803.07728

Example::

    import stable_pretraining as spt

    model = spt.methods.RotNet(encoder_name="nin", num_blocks=4, feature_block=2)
    out = model(torch.randn(8, 3, 32, 32))
    out.loss.backward()
"""

from stable_pretraining.backbone.nin import NIN_CHANNELS  # noqa: F401  (legacy path)

from .forward import ROTNET_ROTATIONS, rotnet
from .method import RotNet, RotNetOutput

__all__ = ["ROTNET_ROTATIONS", "RotNet", "RotNetOutput", "rotnet"]
