"""VISReg: multi-view invariance, centering, variance, and sliced wasserstein distance.

Self-supervised learning via multi-view invariance combined with VISReg, a
sliced goodness-of-fit regularizer that pushes embeddings toward an isotropic
standard Gaussian. VISReg is a drop-in alternative to the Epps-Pulley SIGReg
term used by :class:`~stable_pretraining.methods.LeJEPA`: instead of matching
the empirical characteristic function, it matches the sorted 1-D projections of
the embeddings to the theoretical Gaussian quantiles (a sliced Wasserstein
distance to the standard normal), plus explicit mean-centering and unit-scale
terms. It provides a strong embedding collapse prevention signal, and the
flexibility of regularization terms. It is very useful for low-quality datasets.

References:
    Wu et al. "VISReg." 2026.
    https://arxiv.org/abs/2606.02572

Example::

    from stable_pretraining.methods import VISReg

    model = VISReg("vit_small_patch16_224")

    global_images = [torch.randn(4, 3, 224, 224)] * 2
    all_images = [torch.randn(4, 3, 224, 224)] * 6
    model.train()
    output = model(global_images, all_images)
    output.loss.backward()

    model.eval()
    output = model(images=torch.randn(4, 3, 224, 224))
    features = output.embedding  # [N, D]
"""

from typing import Optional

import timm
import torch.nn as nn

from stable_pretraining.backbone import MLP
from stable_pretraining.methods._base import Method, MethodOutput, multi_crop

from .forward import visreg
from .loss import VISRegLoss
from .meta import META

__all__ = ["VISReg", "VISRegOutput"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
VISRegOutput = MethodOutput


class VISReg(Method):
    """VISReg: multi-view invariance + centering + variance + sliced wasserstein distance :cite:`wu2026visreg`.

    Architecture:
        - **Backbone**: timm ViT (CLS-pooled, ``num_classes=0``)
        - **Projector**: MLP projection head
        - **Loss**: ``(1 - λ) * invariance + (λ * VISReg)``

    Centers are computed from global-view projections only. The invariance
    term penalizes the MSE between each view's projection and the center.
    The VISReg term is a sliced goodness-of-fit regularizer that pushes
    projected embeddings toward an isotropic standard Gaussian, applied
    per view over the batch dimension.

    :param encoder_name: timm model name (e.g., ``"vit_base_patch16_224"``)
    :param projector: Optional projection head. When ``None``, a 3-layer
        BN+ReLU MLP (``embed_dim → 2048 → 2048 → 512``) is created.
    :param num_projections: Random projection directions for the shape term.
        When ``None``, uses ``4 * proj_dim`` (default: None)
    :param lambda_scale: Weight on the VISReg scale (unit-variance) term (default: 1.0)
    :param lambda_shape: Weight on the VISReg shape (sliced-quantile) term (default: 1.0)
    :param lambda_center: Weight on the VISReg center (zero-mean) term (default: 1.0)
    :param lamb: Convex mixing weight λ ∈ [0, 1] between the invariance and
        VISReg terms: ``(1 - λ) * inv + λ * visreg`` (default: 0.9)
    :param pretrained: Load pretrained timm weights
    :param drop_path_rate: Stochastic depth rate for the backbone (default: 0.1)
    :param fused_visreg: Use the optional first-order fused Metal kernel on MPS
        (default: False). Requires full precision (float32; autocast falls back
        to PyTorch) and a batch size whose next power of two fits within the
        GPU's threadgroup limit (up to 1024). Leave disabled for higher-order
        gradients.

    Example::

        model = VISReg("vit_base_patch16_224")
        images = torch.randn(4, 3, 224, 224)

        model.train()
        output = model(
            global_views=[images, images],
            local_views=[images, images],
        )
        output.loss.backward()

        model.eval()
        output = model(images=images)
        features = output.embedding  # [4, 768]

    Example with Lightning::

        import lightning as pl
        from stable_pretraining.methods import VISReg


        class VISRegLightning(pl.LightningModule):
            def __init__(self):
                super().__init__()
                self.model = VISReg("vit_base_patch16_224")

            def training_step(self, batch, batch_idx):
                views = [v["image"] for v in batch["views"]]
                output = self.model(global_views=views, local_views=views)
                self.log("loss", output.loss)
                return output.loss

            def configure_optimizers(self):
                return torch.optim.AdamW(self.parameters(), lr=1e-3)

    Training with :class:`~stable_pretraining.Manager` calls
    ``model(batch, stage="fit")`` on named views ``{"global_0": {"image": ...},
    ..., "local_0": {"image": ...}, ...}`` (from ``MultiViewTransform``); see
    :func:`~stable_pretraining.forward.visreg`.
    """

    forward_fn = visreg
    meta = META
    inputs = multi_crop

    def __init__(
        self,
        encoder_name: str = "vit_base_patch16_224",
        projector: Optional[nn.Module] = None,
        num_projections: Optional[int] = None,
        lambda_scale: float = 1.0,
        lambda_shape: float = 1.0,
        lambda_center: float = 1.0,
        lamb: float = 0.9,
        pretrained: bool = False,
        drop_path_rate: float = 0.1,
        fused_visreg: bool = False,
    ):
        super().__init__()

        self.backbone = timm.create_model(
            encoder_name,
            pretrained=pretrained,
            num_classes=0,
            **({"dynamic_img_size": True} if "vit" in encoder_name else {}),
            drop_path_rate=drop_path_rate,
        )

        embed_dim = self.backbone.embed_dim

        if projector is None:
            projector = nn.Sequential(
                nn.Linear(embed_dim, 512, bias=True),
                MLP(
                    in_channels=512,
                    hidden_channels=[2048, 2048, 512],
                    norm_layer="batch_norm",
                    activation_layer=nn.ReLU,
                    inplace=True,
                    dropout=0.0,
                ),
            )

        self.projector = projector

        self.visreg = VISRegLoss(
            num_projections=num_projections,
            lambda_scale=lambda_scale,
            lambda_shape=lambda_shape,
            lambda_center=lambda_center,
            fused=fused_visreg,
        )
        self.lamb = lamb
        self.embed_dim = embed_dim
