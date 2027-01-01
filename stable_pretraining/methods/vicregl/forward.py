"""VICRegL forward function."""

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from stable_pretraining.methods._common import _get_views_list

__all__ = ["vicregl"]


def _split(encoder: nn.Module, features: torch.Tensor):
    """Return (cls, patches) from the encoder's forward_features.

    The first token is the CLS token when the encoder has one and the sequence
    has more than one token; otherwise the patch tokens are mean-pooled.
    """
    has_cls = (
        hasattr(encoder, "cls_token")
        and encoder.cls_token is not None
        and features.shape[1] > 1
    )
    if has_cls:
        return features[:, 0], features[:, 1:]
    return features.mean(dim=1), features


def vicregl(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for VICRegL (VICReg with local feature matching).

    VICRegL applies the VICReg objective to the global (CLS) projections of two
    views and, on the projected patch tokens, to each patch of the first view
    paired with its most similar patch (cosine similarity) in the second view.
    The two terms are mixed as ``alpha * global + (1 - alpha) * local``.

    Args:
        self: Module instance (automatically bound) with required attributes:

            - encoder: ViT exposing ``forward_features`` (token sequence
              ``[B, N, D]``)
            - projector_global: Projection head for the CLS features
            - projector_local: Projection head for the patch tokens
            - vicreg_loss: VICReg loss applied to both terms
            - alpha: Weight of the global term (e.g. ``0.75``)
        batch: Either a list of view dicts (from MultiViewTransform) or
            a single dict (for validation/single-view)
        stage: Training stage ('train', 'val', or 'test')

    Returns:
        Dictionary containing:

            - 'embedding': CLS features (mean-pooled tokens if the encoder has
              no CLS token)
            - 'loss': Mixed global + local VICReg loss (during training only)
            - 'loss_global': Global term, detached (during training only)
            - 'loss_local': Local term, detached (during training only)
            - 'label': Labels if present (for probes/callbacks)

    Note:
        Introduced in the VICRegL paper :cite:`bardes2022vicregl`. The local
        term here matches patches by feature similarity only (no
        location-based matching).

    Example:
        ::

            import timm
            import torch
            import stable_pretraining as spt
            from stable_pretraining.forward import vicregl

            encoder = timm.create_model("vit_small_patch16_224", num_classes=0)
            module = spt.Module(
                forward=vicregl,
                encoder=encoder,
                projector_global=torch.nn.Linear(384, 2048),
                projector_local=torch.nn.Linear(384, 2048),
                vicreg_loss=spt.losses.VICRegLoss(),
                alpha=0.75,
                optim={"optimizer": {"type": "AdamW", "lr": 1e-3}},
            )
    """
    out = {}

    views = _get_views_list(batch)
    if views is not None:
        # Multi-view training - VICRegL requires exactly 2 views
        if len(views) != 2:
            raise ValueError(
                f"VICRegL requires exactly 2 views, got {len(views)}. "
                "For other configurations, please implement a custom forward function."
            )

        # Global features (CLS) and patch tokens
        f1 = self.encoder.forward_features(views[0]["image"])
        f2 = self.encoder.forward_features(views[1]["image"])
        cls1, p1 = _split(self.encoder, f1)
        cls2, p2 = _split(self.encoder, f2)
        out["embedding"] = torch.cat([cls1, cls2], dim=0)

        # Concatenate labels for callbacks (probes need this)
        if "label" in views[0]:
            out["label"] = torch.cat([view["label"] for view in views], dim=0)

        if self.training:
            z1 = self.projector_global(cls1)
            z2 = self.projector_global(cls2)
            loss_global = self.vicreg_loss(z1, z2)

            # Local: project patch tokens, then match each patch in view1 to its
            # nearest neighbour in view2 (cosine similarity) and apply VICReg on
            # the matched pairs.
            B, N, D = p1.shape
            zl1 = self.projector_local(p1.reshape(B * N, D)).view(B, N, -1)
            zl2 = self.projector_local(p2.reshape(B * N, D)).view(B, N, -1)
            # Normalise, find nearest neighbour per (image, patch).
            nzl1 = F.normalize(zl1, dim=-1)
            nzl2 = F.normalize(zl2, dim=-1)
            sim = nzl1 @ nzl2.transpose(1, 2)  # [B, N, N]
            nn_idx = sim.argmax(dim=-1)  # [B, N]
            idx = nn_idx.unsqueeze(-1).expand(-1, -1, zl2.shape[-1])
            zl2_aligned = torch.gather(zl2, dim=1, index=idx)
            loss_local = self.vicreg_loss(
                zl1.reshape(B * N, -1), zl2_aligned.reshape(B * N, -1)
            )

            out["loss"] = self.alpha * loss_global + (1 - self.alpha) * loss_local
            out["loss_global"] = loss_global.detach()
            out["loss_local"] = loss_local.detach()
            self.log(
                f"{stage}/loss",
                out["loss"],
                on_step=True,
                on_epoch=True,
                sync_dist=True,
            )
    else:
        # Single-view validation
        features = self.encoder.forward_features(batch["image"])
        out["embedding"], _ = _split(self.encoder, features)
        if "label" in batch:
            out["label"] = batch["label"]

    return out
