"""Sub-JEPA forward function."""

from typing import Any

import torch

__all__ = ["subjepa"]


def subjepa(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Encode trajectories and predict next latents with Sub-JEPA regularization.

    Args:
        self: Module with backbone, predictor, and subjepa_loss attributes, and
            an optional ``projector`` mapping backbone features to the latents.
        batch: Dict with image [B, T, ...] and action [B, T-1, A] (or T actions).
            Without actions, image is interpreted as independent observations.
        stage: Module stage (fit, validate, test) or train/val aliases.

    Returns:
        Dict with embedding [B, T, D], prediction, target, and loss components.
        With a ``projector``, embedding holds the backbone features [B, T, E]
        and projection the latents [B, T, D] fed to the predictor and loss.
        Without actions, returns only embedding [B, D].

    Note:
        Targets remain differentiable, as in the authors' released code.
        The predictor must be causal and return one next-state latent per input.
        Evaluation without actions supports ordinary embedding callbacks.
        Introduced in Sub-JEPA :cite:`zhao2026subjepa`.
    """
    images = batch["image"]
    if "action" not in batch:
        if stage in ("train", "fit"):
            raise ValueError("Sub-JEPA training requires an action trajectory")
        return {"embedding": self.backbone(images)}
    actions = batch["action"]
    if images.ndim < 3 or images.shape[1] < 2:
        raise ValueError("image must have shape [batch, time >= 2, ...]")
    batch_size, length = images.shape[:2]
    if (
        actions.ndim != 3
        or actions.shape[0] != batch_size
        or actions.shape[1] not in (length - 1, length)
        or actions.shape[-1] < 1
    ):
        raise ValueError("action must have shape [batch, time-1 (or time), action_dim]")
    if hasattr(self, "action_dim") and actions.shape[-1] != self.action_dim:
        raise ValueError("action last dimension must match action_dim")
    embedding = self.backbone(images.flatten(0, 1))
    projector = getattr(self, "projector", None)
    latent = embedding if projector is None else projector(embedding)
    if latent.ndim != 2 or latent.shape != (
        batch_size * length,
        self.subjepa_loss.embed_dim,
    ):
        raise ValueError(
            "backbone must return [batch * time, embed_dim]"
            if projector is None
            else "projector must return [batch * time, embed_dim]"
        )
    latent = latent.reshape(batch_size, length, -1)
    target = latent[:, 1:]
    prediction = self.predictor(latent[:, :-1], actions[:, : length - 1])
    output = self.subjepa_loss(prediction, target, latent)
    self.log_dict(
        {f"{stage}/{key}": value.detach() for key, value in output.items()},
        on_step=stage in ("train", "fit"),
        on_epoch=True,
        sync_dist=True,
        batch_size=batch_size,
    )
    result = {
        **output,
        "embedding": embedding.reshape(batch_size, length, -1),
        "prediction": prediction,
        "target": target,
    }
    if projector is not None:
        result["projection"] = latent
    return result
