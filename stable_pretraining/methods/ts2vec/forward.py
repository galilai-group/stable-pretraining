"""TS2Vec forward function."""

from typing import Any

import torch

__all__ = ["ts2vec"]


def _ts2vec_crops(
    x: torch.Tensor, temporal_unit: int
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Sample reference-style contexts sharing an aligned temporal overlap."""
    if x.ndim != 3 or x.shape[0] == 0:
        raise ValueError("series must have shape [B, T, C] with a nonempty batch")
    length = x.shape[1]
    minimum = 2 ** (temporal_unit + 1)
    if length < minimum:
        raise ValueError(
            f"Training requires at least {minimum} timestamps for temporal_unit={temporal_unit}"
        )
    overlap = int(torch.randint(minimum, length + 1, ()).item())
    left = int(torch.randint(length - overlap + 1, ()).item())
    right = left + overlap
    context_left = int(torch.randint(left + 1, ()).item())
    context_right = int(torch.randint(right, length + 1, ()).item())
    offset = torch.randint(
        -context_left, length - context_right + 1, (x.shape[0],), device=x.device
    )
    rows = torch.arange(x.shape[0], device=x.device)[:, None]
    first = offset[:, None] + torch.arange(context_left, right, device=x.device)
    second = offset[:, None] + torch.arange(left, context_right, device=x.device)
    return x[rows, first], x[rows, second], overlap


def ts2vec(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Encode time series and contrast aligned timestamps across random contexts.

    Args:
        self: Module with ``backbone`` and ``ts2vec_loss``. Evaluation uses
            ``averaged_backbone`` when present; attach ``TS2VecAveraging`` to
            update it when using the composable Module interface.
        batch: ``series`` tensor [B, T, C] and optional ``label`` tensor [B].
            Instead of ``series``, two pre-cropped contexts may be given as
            ``views=[{"series": first}, {"series": second}]`` [B, T1, C] and
            [B, T2, C] with an optional ``overlap``: the last (``first``) and
            first (``second``) ``overlap`` timestamps are the same timestamps
            of the same series; ``overlap`` defaults to the common length of
            two equal-length, fully aligned contexts.
        stage: Lightning stage name. Training is controlled by module mode.

    Returns:
        ``timestamp_embedding`` [B, overlap, D] during training or [B, T, D]
        during evaluation; ``embedding`` [B, D] is its temporal maximum.
        Training additionally returns scalar ``loss``. Labels are preserved.
        With pre-cropped ``views``, the loss is computed in every mode with
        ``backbone`` and the embeddings of both contexts are concatenated
        ([2B, overlap, D] and [2B, D]).

    Note:
        The two views share timestamps but have different surrounding context
        and independently sampled timestamp masks. No projector is used.
        Instance negatives are local to each rank; no embeddings are gathered
        across ranks. DDP synchronizes gradients only, so a larger world size
        does not increase the negative pool for a fixed per-rank batch size.
    """
    out = {}
    if "views" in batch:
        first, second = (view["series"] for view in batch["views"])
        overlap = batch.get("overlap")
        if overlap is None:
            if first.shape[1] != second.shape[1]:
                raise ValueError("Views of different lengths need an explicit overlap.")
            overlap = first.shape[1]
        if not 1 <= overlap <= min(first.shape[1], second.shape[1]):
            raise ValueError("overlap must be in [1, min(T1, T2)].")
        z1 = self.backbone(first)[:, -overlap:]
        z2 = self.backbone(second)[:, :overlap]
        out["loss"] = self.ts2vec_loss(z1, z2)
        self.log(
            f"{stage}/loss",
            out["loss"],
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            batch_size=first.shape[0],
        )
        out["timestamp_embedding"] = torch.cat([z1, z2], dim=0)
        out["embedding"] = torch.cat([z1.amax(dim=1), z2.amax(dim=1)], dim=0)
        return out
    x = batch["series"]
    if self.training:
        first, second, overlap = _ts2vec_crops(x, self.ts2vec_loss.temporal_unit)
        z1 = self.backbone(first)[:, -overlap:]
        z2 = self.backbone(second)[:, :overlap]
        out["loss"] = self.ts2vec_loss(z1, z2)
        timestamps = z1
        self.log(
            f"{stage}/loss",
            out["loss"],
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            batch_size=x.shape[0],
        )
    else:
        encoder = getattr(self, "averaged_backbone", self.backbone)
        timestamps = encoder(x)
    out["timestamp_embedding"] = timestamps
    out["embedding"] = timestamps.amax(dim=1)
    if "label" in batch:
        out["label"] = batch["label"]
    return out
