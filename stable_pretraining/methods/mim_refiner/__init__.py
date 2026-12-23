"""MIM-Refiner: A Contrastive Learning Boost from Intermediate Pre-Trained Representations.

Alkin et al., ICLR 2025. https://arxiv.org/abs/2402.10093

Example::

    import stable_pretraining as spt

    mae = spt.methods.MAE("vit_base_patch16_224")  # e.g. after MAE pretraining
    model = spt.methods.MIMRefiner(pretrained_encoder=mae.encoder.vit)
"""

from .method import MIMRefiner, MIMRefinerOutput

__all__ = ["MIMRefiner", "MIMRefinerOutput"]
