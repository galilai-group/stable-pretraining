"""LeWorldModel training objective."""

import torch
from torch import nn


class LeWMLoss(nn.Module):
    """LeWorldModel objective: latent prediction MSE plus weighted SIGReg.

    Args:
        sigreg: Regularizer applied to ``[T, B, D]`` embeddings, e.g.
            :class:`~stable_pretraining.methods.lewm_components.architecture.SIGReg`.
        sigreg_weight: Weight of the SIGReg term.
    """

    def __init__(
        self,
        sigreg: nn.Module,
        sigreg_weight: float = 0.1,
    ):
        super().__init__()
        self.sigreg = sigreg
        self.sigreg_weight = sigreg_weight

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        embeddings: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute the losses.

        Args:
            pred: Predicted latents ``[B, T', D]``.
            target: Target latents ``[B, T', D]``.
            embeddings: All latents ``[B, T, D]`` for SIGReg.

        Returns:
            Dict with ``pred_loss``, ``sigreg_loss`` and ``loss``.
        """
        if pred.shape != target.shape:
            raise ValueError(
                f"prediction {tuple(pred.shape)} and target {tuple(target.shape)} "
                "differ: clips must have history_size + num_preds frames"
            )
        pred_loss = (pred - target).pow(2).mean()
        sigreg_loss = self.sigreg(embeddings.transpose(0, 1))

        return {
            "pred_loss": pred_loss,
            "sigreg_loss": sigreg_loss,
            "loss": pred_loss + self.sigreg_weight * sigreg_loss,
        }
