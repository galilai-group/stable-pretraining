"""CMC forward function."""

from typing import Any, Optional

import torch

from stable_pretraining.methods._common import _get_views_list
from stable_pretraining.utils import all_gather, get_rank

__all__ = ["cmc"]


def cmc(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for CMC (Contrastive Multiview Coding).

    CMC learns representations by maximizing agreement between two "views"
    of the same image that are different channels of CIE Lab color space —
    the L (luminance) channel and the ab (chrominance) channels — rather
    than between two independently augmented copies. Because the two views
    have a different number of channels, each is processed by its own
    encoder/projector pair.

    Args:
        self: Module instance (automatically bound) with required attributes:

            - backbone_l: Feature extraction network for the L (1-channel) view
            - backbone_ab: Feature extraction network for the ab (2-channel) view
            - projector_l: Projection head for the L embedding
            - projector_ab: Projection head for the ab embedding
            - cmc_loss: Bidirectional InfoNCE loss (e.g. ``spt.losses.CLIPLoss``)
            - queue_l / queue_ab (optional): :class:`~stable_pretraining.callbacks.queues.UnsortedQueue`
              FIFO queues of past L / ab projections. If both are present,
              each view is additionally contrasted against the *other* view's
              queue (extra negatives only; the paper instead samples 16384
              negatives from a per-instance momentum memory bank); if absent,
              negatives are only the in-batch/cross-GPU candidates (see Note
              below).

        batch: A list of exactly 2 view dicts produced by
            ``stable_pretraining.data.transforms.RGBToLabViews`` — the L
            view first, the ab view second.
        stage: Training stage ('train', 'val', or 'test')

    Returns:
        Dictionary containing:
            - 'embedding': Concatenation of the L and ab embeddings
            - 'loss': Bidirectional InfoNCE loss (during training only)
            - 'label': Labels if present (for probes/callbacks)

    Note:
        Introduced in the CMC paper :cite:`tian2020contrastive`. Negatives are
        the *other* samples of the batch, gathered across all DDP ranks (via
        ``cmc_loss``, e.g. :class:`~stable_pretraining.losses.CLIPLoss`'s own
        ``all_gather``) — so under DDP every anchor is contrasted against
        every other rank's batch, not just its own. When ``queue_l`` /
        ``queue_ab`` are set, each rank *additionally* contrasts against its
        own FIFO memory bank of earlier projections; the bank itself is
        **not** gathered or synchronized across ranks (each rank keeps and
        checkpoints its own, following
        :class:`~stable_pretraining.methods.pirl.PIRL`'s ``UnsortedQueue``
        usage) — it only adds more negatives, it does not change which
        in-batch candidates are shared across GPUs.

    Example:
        ::

            import stable_pretraining as spt
            from stable_pretraining.forward import cmc
            from stable_pretraining.callbacks.queues import UnsortedQueue

            module = spt.Module(
                forward=cmc,
                backbone_l=spt.backbone.from_torchvision(
                    "resnet18", low_resolution=True, in_channels=1
                ),
                backbone_ab=spt.backbone.from_torchvision(
                    "resnet18", low_resolution=True, in_channels=2
                ),
                projector_l=torch.nn.Linear(512, 128),
                projector_ab=torch.nn.Linear(512, 128),
                cmc_loss=spt.losses.CLIPLoss(temperature=0.07),
                # Optional memory-bank negatives (paper uses 16384); omit
                # queue_l/queue_ab to use in-batch negatives only.
                queue_l=UnsortedQueue(max_length=16384, shape=(128,)),
                queue_ab=UnsortedQueue(max_length=16384, shape=(128,)),
                optim={"optimizer": {"type": "LARS", "lr": 5}},
            )
    """
    out = {}

    views = _get_views_list(batch)
    if views is None or len(views) != 2:
        raise ValueError(
            "CMC requires exactly 2 views (L and ab), produced by "
            "stable_pretraining.data.transforms.RGBToLabViews. "
            f"Got {0 if views is None else len(views)} view(s)."
        )

    l_view, ab_view = views
    l_features = self.backbone_l(l_view["image"])
    ab_features = self.backbone_ab(ab_view["image"])
    out["embedding"] = torch.cat([l_features, ab_features], dim=-1)

    if "label" in l_view:
        out["label"] = l_view["label"]

    if self.training:
        l_proj = self.projector_l(l_features)
        ab_proj = self.projector_ab(ab_features)

        queue_l = getattr(self, "queue_l", None)
        queue_ab = getattr(self, "queue_ab", None)
        if queue_l is not None and queue_ab is not None:
            bank_l = queue_l.get().detach()
            bank_ab = queue_ab.get().detach()
            out["loss"] = _cmc_bidirectional_loss(
                self.cmc_loss, l_proj, ab_proj, bank_l, bank_ab
            )
            queue_l.append(l_proj.detach())
            queue_ab.append(ab_proj.detach())
        else:
            out["loss"] = _cmc_bidirectional_loss(self.cmc_loss, l_proj, ab_proj)

        self.log(
            f"{stage}/loss",
            out["loss"],
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            prog_bar=True,
        )

    return out


def _cmc_bidirectional_loss(
    loss_fn,
    l_proj: torch.Tensor,
    ab_proj: torch.Tensor,
    bank_l: Optional[torch.Tensor] = None,
    bank_ab: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Bidirectional InfoNCE between L/ab projections, with optional memory bank.

    Mirrors :class:`~stable_pretraining.losses.CLIPLoss`'s own
    gather-then-cross-entropy computation (so under DDP the in-batch
    candidates still span every rank), but additionally appends
    ``bank_l``/``bank_ab`` — extra negative candidates that are **not**
    gathered across ranks, i.e. a per-rank memory bank — after the gathered
    in-batch block. Appending them after (rather than before) the gathered
    block keeps the positive's target index equal to ``rank * batch + i``,
    exactly as in :class:`CLIPLoss`.

    :param loss_fn: An :class:`InfoNCELoss`-like module exposing ``_compute``
        and ``temperature`` (e.g. :class:`~stable_pretraining.losses.CLIPLoss`).
    :param l_proj: Local L-view projections ``[B, P]``.
    :param ab_proj: Local ab-view projections ``[B, P]``.
    :param bank_l: Extra L negatives from the memory bank ``[K, P]``, or
        ``None``/empty to disable the bank.
    :param bank_ab: Extra ab negatives from the memory bank ``[K, P]``, or
        ``None``/empty to disable the bank.
    """
    batch = l_proj.size(0)
    offset = get_rank() * batch
    targets = offset + torch.arange(batch, device=l_proj.device)

    candidates_ab = torch.cat(all_gather(ab_proj), dim=0)
    candidates_l = torch.cat(all_gather(l_proj), dim=0)

    if bank_ab is not None and bank_ab.numel() > 0:
        candidates_ab = torch.cat(
            [candidates_ab, bank_ab.to(candidates_ab.dtype)], dim=0
        )
    if bank_l is not None and bank_l.numel() > 0:
        candidates_l = torch.cat([candidates_l, bank_l.to(candidates_l.dtype)], dim=0)

    loss_l = loss_fn._compute(anchors=l_proj, candidates=candidates_ab, targets=targets)
    loss_ab = loss_fn._compute(
        anchors=ab_proj, candidates=candidates_l, targets=targets
    )
    return 0.5 * (loss_l + loss_ab)
