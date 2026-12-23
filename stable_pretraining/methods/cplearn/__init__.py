"""CPLearn: Collapse-Proof Non-Contrastive Self-Supervised Learning.

Sansone, Lebailly & Tuytelaars, ICML 2025. https://arxiv.org/abs/2410.04959

Example::

    import stable_pretraining as spt

    model = spt.methods.CPLearn(encoder_name="resnet18", low_resolution=True)
"""

from .forward import cplearn
from .loss import CPLearnLoss
from .method import CPLearn, CPLearnOutput
from .modules import CPLearnProjector

__all__ = ["CPLearn", "CPLearnOutput", "CPLearnLoss", "CPLearnProjector", "cplearn"]
