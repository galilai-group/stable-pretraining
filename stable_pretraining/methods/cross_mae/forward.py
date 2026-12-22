"""CrossMAE forward function."""

from typing import Any

import torch
import torch.nn.functional as F

from stable_pretraining.backbone import patchify

__all__ = ["cross_mae"]


def _random_mask(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    B, N, D = x.shape
    n_visible = int(N * (1.0 - self.mask_ratio))
    n_skipped = int(N * (self.mask_ratio - self.kept_mask_ratio))

    noise = torch.rand(B, N, device=x.device)
    ids_shuffle = noise.argsort(dim=1)
    ids_restore = ids_shuffle.argsort(dim=1)
    ids_keep = ids_shuffle[:, :n_visible]
    visible = torch.gather(
        x,
        dim=1,
        index=ids_keep.unsqueeze(-1).expand(-1, -1, D),
    )

    mask = torch.ones(B, N, dtype=torch.bool, device=x.device)
    mask[:, : n_visible + n_skipped] = False
    mask = torch.gather(mask, dim=1, index=ids_restore)
    return visible, mask


def _patch_pos_embed(self, x: torch.Tensor) -> torch.Tensor:
    pos_embed = self.encoder.pos_embed
    return x + pos_embed[:, -x.shape[1] :, :]


def _append_cls(self, x: torch.Tensor) -> torch.Tensor:
    if not self.has_cls:
        return x
    cls = self.encoder.cls_token.expand(x.shape[0], -1, -1)
    return torch.cat([cls, x], dim=1)


def _pool(self, tokens: torch.Tensor) -> torch.Tensor:
    if self.has_cls:
        return tokens[:, 0]
    return tokens.mean(dim=1)


def _encode(
    self,
    images: torch.Tensor,
    mask: bool,
) -> tuple[torch.Tensor | list[torch.Tensor], torch.Tensor, torch.Tensor]:
    x = self.encoder.patch_embed(images)
    x = _patch_pos_embed(self, x)
    if mask:
        x, pred_mask = _random_mask(self, x)
    else:
        pred_mask = torch.zeros(
            x.shape[:2],
            dtype=torch.bool,
            device=x.device,
        )

    x = _append_cls(self, x)
    x = self.encoder.pos_drop(x)

    feature_maps = []
    if self.use_input:
        feature_maps.append(x)

    for idx, block in enumerate(self.encoder.blocks):
        x = block(x)
        if idx in self.use_feature_maps:
            feature_maps.append(x)

    encoded = self.encoder.norm(x)
    context = feature_maps if self.decoder.weight_feature_maps and mask else encoded
    return context, _pool(self, encoded), pred_mask


def _mask_indices(mask: torch.Tensor) -> torch.Tensor:
    order = torch.argsort(mask.int(), dim=1, stable=True)
    return order[:, -int(mask.sum(dim=1)[0].item()) :]


def _targets(self, images: torch.Tensor, query_idx: torch.Tensor) -> torch.Tensor:
    targets = patchify(
        images,
        patch_size=(self.in_channels, self.patch_size, self.patch_size),
    )
    targets = torch.gather(
        targets,
        dim=1,
        index=query_idx.unsqueeze(-1).expand(-1, -1, targets.shape[-1]),
    )
    if self.norm_pix_loss:
        mean = targets.mean(dim=-1, keepdim=True)
        var = targets.var(dim=-1, keepdim=True)
        targets = (targets - mean) / (var + 1e-6).sqrt()
    return targets


def cross_mae(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for CrossMAE :cite:`fu2025rethinking`.

    The encoder sees only the visible patches (MAE masking); the decoder's mask
    queries cross-attend to the encoder tokens (or to a learned per-layer mix of
    encoder feature maps) and reconstruct a ``kept_mask_ratio`` subset of the
    masked patches, with an MSE loss on (optionally per-patch normalised) pixels.

    Args:
        self: Module instance (automatically bound) with required attributes:

            - encoder: timm-style ViT (``patch_embed``, optional ``cls_token``,
              ``pos_embed``, ``pos_drop``, ``blocks``, ``norm``)
            - decoder: :class:`~stable_pretraining.methods.cross_mae.CrossMAEDecoder`
            - has_cls: Whether the encoder prepends a CLS token
            - use_feature_maps: Encoder block indices fed to the decoder mixer
            - use_input, mask_ratio, kept_mask_ratio, norm_pix_loss,
              patch_size, in_channels: Hyperparameters
        batch: Dict with ``"image"`` (``[B, C, H, W]``) and optional ``"label"``
        stage: Training stage (``"fit"``, ``"validate"``, ...)

    Returns:
        Dictionary containing:

            - 'embedding': CLS token (or mean token) of the encoder output; from
              the visible patches in training (detached), from all patches in
              evaluation
            - 'loss': MSE reconstruction loss on the predicted patches (training only)
            - 'predictions', 'targets', 'mask': Decoder outputs, pixel targets and
              the boolean mask of reconstructed patches (training only)
            - 'label': Labels if present (for probes/callbacks)
    """
    out = {}
    images = batch["image"]
    if not self.training:
        _, embedding, _ = _encode(self, images, mask=False)
        out["embedding"] = embedding
    else:
        context, embedding, mask = _encode(self, images, mask=True)
        query_idx = _mask_indices(mask)
        predictions = self.decoder(context, query_idx)
        targets = _targets(self, images.to(predictions.dtype), query_idx)
        loss = F.mse_loss(predictions, targets)

        out["loss"] = loss
        out["embedding"] = embedding.detach()
        out["predictions"] = predictions
        out["targets"] = targets.detach()
        out["mask"] = mask
        self.log(
            f"{stage}/loss",
            out["loss"],
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )

    if "label" in batch:
        out["label"] = batch["label"]
    return out
