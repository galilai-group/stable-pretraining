"""LeWM forward function."""

from typing import Any

import torch

__all__ = ["lewm"]


def lewm(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
    """Compute the LeWM prediction and regularization losses.

    Args:
        self: Stable Pretraining module containing the world model.
        batch: Dictionary containing image sequences (``"pixels"``) and
            actions (``"action"``). Without ``"action"`` the frames are only
            encoded and no loss is computed.
        stage: Training, validation, or test stage.

    Returns:
        Dictionary containing embeddings and training losses, and the
        predicted latents (``"prediction"``) when actions are given.

    Note:
        Introduced in LeWorldModel :cite:`maes2026lewm`.
        Both context and target embeddings receive gradients,
        matching the official LeWM implementation.
    """
    if "action" not in batch:
        output = self.model.encode(batch)
        output["embedding"] = output["emb"]
        return output

    batch["action"] = torch.nan_to_num(batch["action"], nan=0.0)

    output = self.model.encode(batch)

    emb = output["emb"]
    act_emb = output["act_emb"]

    ctx_emb = emb[:, : self.history_size]
    ctx_act = act_emb[:, : self.history_size]

    tgt_emb = emb[:, self.num_preds :]
    pred_emb = self.model.predict(ctx_emb, ctx_act)

    output.update(self.loss_fn(pred_emb, tgt_emb, emb))
    output["embedding"] = emb
    output["prediction"] = pred_emb

    # Log prediction, regularization, and total losses
    self.log_dict(
        {
            f"{stage}/pred_loss": output["pred_loss"].detach(),
            f"{stage}/sigreg_loss": output["sigreg_loss"].detach(),
            f"{stage}/loss": output["loss"].detach(),
        },
        on_step=True,
        sync_dist=True,
    )

    return output
