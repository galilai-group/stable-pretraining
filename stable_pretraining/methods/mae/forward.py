"""MAE forward function."""

from typing import Any

import torch

__all__ = ["mae"]


def mae(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Forward function for MAE (Masked Autoencoders) :cite:`he2022masked`.

    The encoder sees only the visible patches (its masking module drops the
    others in training mode); the decoder reconstructs every patch and the loss
    is computed on the masked patches. In evaluation mode the encoder does not
    mask, the full image is reconstructed and no loss is computed.

    Args:
        self: Module instance (automatically bound) with required attributes:

            - encoder: :class:`~stable_pretraining.backbone.MaskedEncoder`
              (masks in training mode)
            - decoder: :class:`~stable_pretraining.backbone.MAEDecoder`
            - loss_fn: :class:`~stable_pretraining.losses.MAELoss`
              (``mask_only=True``)
        batch: Dict with ``"image"`` (``[B, C, H, W]``) and optional ``"label"``
        stage: Training stage (``"fit"``, ``"validate"``, ...)

    Returns:
        Dictionary containing:

            - 'embedding': Mean of the encoded patch tokens (visible patches
              only in training, where it is detached)
            - 'loss': Reconstruction loss on masked patches (training only)
            - 'predictions': Reconstructed patches ``[B, N, patch_dim]``
            - 'mask': Binary mask, 1 = masked, 0 = visible ``[B, N]``
            - 'num_masked', 'num_visible': Patch counts per image
            - 'label': Labels if present (for probes/callbacks)
    """
    out = {}
    images = batch["image"]
    enc_out = self.encoder(images)

    # Decode (output_masked_only=False gives full reconstruction)
    encoded_patches = enc_out.encoded[:, self.encoder.num_prefix_tokens :]
    predictions = self.decoder(
        encoded_patches,
        enc_out.mask,
        ids_keep=enc_out.ids_keep,
        output_masked_only=False,
    )

    if self.training:
        loss = self.loss_fn(predictions, images.to(predictions.dtype), enc_out.mask)
        num_masked = int(enc_out.mask.sum(dim=1)[0].item())
        out["loss"] = loss
        out["embedding"] = encoded_patches.mean(dim=1).detach()
        self.log(
            f"{stage}/loss",
            out["loss"],
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )
    else:
        num_masked = 0
        out["embedding"] = encoded_patches.mean(dim=1)

    out["predictions"] = predictions
    out["mask"] = enc_out.mask
    out["num_masked"] = num_masked
    out["num_visible"] = enc_out.mask.shape[1] - num_masked
    if "label" in batch:
        out["label"] = batch["label"]
    return out
