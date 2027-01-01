"""LeJEPA: Latent Embedding Joint-Embedding Predictive Architecture.

Self-supervised learning via multi-view invariance combined with a
sliced goodness-of-fit test (SIGReg) that pushes embeddings toward
an isotropic Gaussian.

References:
    Balestriero & LeCun. "LeJEPA: Provable and Scalable
    Self-Supervised Learning Without the Heuristics." 2025.
    https://arxiv.org/abs/2511.08544

Example::

    from stable_pretraining.methods import LeJEPA

    model = LeJEPA("vit_small_patch16_224")

    global_images = [torch.randn(4, 3, 224, 224)] * 2
    all_images = [torch.randn(4, 3, 224, 224)] * 6
    model.train()
    output = model(global_images, all_images)
    output.loss.backward()

    model.eval()
    output = model(images=torch.randn(4, 3, 224, 224))
    features = output.embedding  # [N, D]
"""

from typing import Optional, Union

import torch.nn as nn

from stable_pretraining.backbone import MLP
from stable_pretraining.methods._base import Method, MethodOutput, multi_crop
from stable_pretraining.methods._common import _build_encoder, _resolve_embed_dim

from .forward import lejepa
from .modules import SlicedEppsPulley
from .meta import META

__all__ = ["LeJEPA", "LeJEPAOutput"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
LeJEPAOutput = MethodOutput


class LeJEPA(Method):
    """LeJEPA: multi-view invariance + sliced Epps-Pulley SIGReg :cite:`balestriero2025lejepa`.

    Architecture:
        - **Backbone**: timm ViT (CLS-pooled, ``num_classes=0``)
        - **Projector**: MLP projection head
        - **Loss**: ``invariance + (λ * SIGReg)``

    Centers are computed from global-view projections only.  The invariance
    term penalises the MSE between each view's projection and the center.
    The SIGReg term is a sliced goodness-of-fit test that pushes
    projected embeddings toward an isotropic Gaussian, averaged over views.

    :param encoder_name: timm model name (e.g., ``"vit_base_patch16_224"``), or an
        ``nn.Module`` mapping a batch to ``[N, embed_dim]`` features (e.g. a 3D ViT).
    :param projector: Optional projection head.  When ``None``, a 3-layer
        BN+ReLU MLP (``embed_dim → 2048 → 2048 → 512``) is created.
    :param n_slices: Random projection directions for the goodness-of-fit test (default: 1024)
    :param t_max: EP integration upper bound (default: 3.0)
    :param n_points: EP quadrature nodes (default: 17)
    :param lamb: SIGReg weight λ (default: 0.02)
    :param pretrained: Load pretrained timm weights
    :param fused_sigreg: Use Triton for first-order SIGReg on NVIDIA Ampere or
        newer GPUs, including DDP and mixed precision. Requires FP32 buffers
        and at most 33 quadrature points. On H200, fusion can be slower at
        256 samples and typically helps from about 1,024 samples per GPU.
        Unsupported inputs and torch.compile fall back to PyTorch. Leave
        disabled for higher-order gradients.
    :param embed_dim: Encoder output size. Defaults to the encoder's ``.embed_dim``;
        required for a module without that attribute. ``pretrained`` and
        ``drop_path_rate`` are ignored for a module.

    Example::

        model = LeJEPA("vit_base_patch16_224")
        images = torch.randn(4, 3, 224, 224)

        model.train()
        output = model(
            global_views=[images, images],
            all_views=[images, images, images, images],
        )
        output.loss.backward()

        model.eval()
        output = model(images=images)
        features = output.embedding  # [4, 768]

    Example with Lightning::

        import lightning as pl
        from stable_pretraining.methods import LeJEPA


        class LeJEPALightning(pl.LightningModule):
            def __init__(self):
                super().__init__()
                self.model = LeJEPA("vit_base_patch16_224")

            def training_step(self, batch, batch_idx):
                views = [v["image"] for v in batch["views"]]
                output = self.model(global_views=views, all_views=views)
                self.log("loss", output.loss)
                return output.loss

            def configure_optimizers(self):
                return torch.optim.AdamW(self.parameters(), lr=1e-3)

    Training with :class:`~stable_pretraining.Manager` calls
    ``model(batch, stage="fit")`` on named views ``{"global_0": {"image": ...},
    ..., "local_0": {"image": ...}, ...}`` (from ``MultiViewTransform``); see
    :func:`~stable_pretraining.forward.lejepa`.
    """

    forward_fn = lejepa
    meta = META
    inputs = multi_crop

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_base_patch16_224",
        projector: Optional[nn.Module] = None,
        n_slices: int = 1024,
        t_max: float = 3.0,
        n_points: int = 17,
        lamb: float = 0.02,
        pretrained: bool = False,
        drop_path_rate: float = 0.1,
        fused_sigreg: bool = False,
        *,
        embed_dim: Optional[int] = None,
    ):
        super().__init__()

        self.backbone = _build_encoder(
            encoder_name, pretrained=pretrained, drop_path_rate=drop_path_rate
        )
        embed_dim = _resolve_embed_dim(self.backbone, embed_dim)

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

        self.sigreg = SlicedEppsPulley(
            num_slices=n_slices, t_max=t_max, n_points=n_points, fused=fused_sigreg
        )
        self.lamb = lamb
        self.embed_dim = embed_dim
