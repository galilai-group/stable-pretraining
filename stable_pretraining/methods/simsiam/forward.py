"""SimSiam forward function."""

from typing import Any

import torch
import torch.nn.functional as F

from stable_pretraining.methods._common import _embed_views, _get_views_list

__all__ = ["simsiam"]


def _neg_cos_sim(p: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Symmetric negative cosine similarity loss with stop-gradient on z."""
    z = z.detach()
    p = F.normalize(p, dim=-1)
    z = F.normalize(z, dim=-1)
    return -(p * z).sum(dim=-1).mean()


def simsiam(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for SimSiam (Simple Siamese representation learning).

    SimSiam trains a siamese network without negatives or a momentum encoder:
    the predictor output of each view regresses the stop-gradient projection
    of the other view under a negative cosine similarity.

    Args:
        self: Module instance (automatically bound) with required attributes:
            - backbone: Feature extraction network
            - projector: Projection head
            - predictor: Prediction head applied to the projections
        batch: Either a list of view dicts (from MultiViewTransform) or
            a single dict (for validation/single-view)
        stage: Training stage ('train', 'val', or 'test')

    Returns:
        Dictionary containing:
            - 'embedding': Feature representations from backbone
            - 'loss': Symmetric negative cosine similarity (during training only)
            - 'label': Labels if present (for probes/callbacks)

    Note:
        Introduced in the SimSiam paper :cite:`chen2021exploring`.

    Example:
        ::

            import torch
            import stable_pretraining as spt
            from stable_pretraining.forward import simsiam

            backbone = spt.backbone.from_torchvision("resnet50")
            module = spt.Module(
                forward=simsiam,
                backbone=backbone,
                projector=torch.nn.Linear(2048, 2048),
                predictor=torch.nn.Linear(2048, 2048),
                optim={"optimizer": {"type": "SGD", "lr": 0.05, "momentum": 0.9}},
            )
    """
    out = {}

    views = _get_views_list(batch)
    if views is not None:
        # Multi-view training - SimSiam requires exactly 2 views
        if len(views) != 2:
            raise ValueError(
                f"SimSiam requires exactly 2 views, got {len(views)}. "
                "For other configurations, please implement a custom forward function."
            )

        embeddings = _embed_views(self.backbone, [view["image"] for view in views])
        out["embedding"] = torch.cat(embeddings, dim=0)

        # Concatenate labels for callbacks (probes need this)
        if "label" in views[0]:
            out["label"] = torch.cat([view["label"] for view in views], dim=0)

        if self.training:
            projections = [self.projector(emb) for emb in embeddings]
            predictions = [self.predictor(proj) for proj in projections]
            out["loss"] = (
                _neg_cos_sim(predictions[0], projections[1])
                + _neg_cos_sim(predictions[1], projections[0])
            ) / 2
            self.log(
                f"{stage}/loss",
                out["loss"],
                on_step=True,
                on_epoch=True,
                sync_dist=True,
            )
    else:
        # Single-view validation
        out["embedding"] = self.backbone(batch["image"])
        if "label" in batch:
            out["label"] = batch["label"]

    return out
