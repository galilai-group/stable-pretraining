"""LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics.

Balestriero & LeCun, 2025. https://arxiv.org/abs/2511.08544

Example::

    import stable_pretraining as spt

    model = spt.methods.LeJEPA("vit_small_patch16_224")
"""

from .forward import lejepa
from .method import LeJEPA, LeJEPAOutput
from .modules import EppsPulley, SlicedEppsPulley  # noqa: F401  (legacy path)

__all__ = ["LeJEPA", "LeJEPAOutput", "lejepa"]
