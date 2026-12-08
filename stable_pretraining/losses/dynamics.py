"""Dynamics-model losses.

This module contains losses for training probabilistic dynamics models,
such as the ensemble members used in PETS.
"""

import torch


class GaussianNLLLoss(torch.nn.Module):
    """Gaussian negative log-likelihood with a log-variance bound penalty.

    Used to train the probabilistic dynamics ensemble in PETS :cite:`chua2018deep`.
    The penalty keeps the learnable log-variance bounds tight, which stabilizes
    the predicted variance.

    Args:
        bound_coef (float, optional): Weight of the penalty on the log-variance
            bounds. Default is 0.01.
    """

    def __init__(self, bound_coef: float = 0.01):
        super().__init__()
        self.bound_coef = bound_coef

    def forward(
        self,
        mean: torch.Tensor,
        log_var: torch.Tensor,
        target: torch.Tensor,
        max_log_var: torch.Tensor,
        min_log_var: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the Gaussian NLL loss.

        Args:
            mean: Predicted mean [B, D]
            log_var: Predicted log-variance [B, D]
            target: Regression target [B, D]
            max_log_var: Upper log-variance bound [D]
            min_log_var: Lower log-variance bound [D]

        Returns:
            Scalar loss value (NLL averaged over batch and dimensions, plus bound penalty)
        """
        mean, log_var, target = mean.float(), log_var.float(), target.float()
        inv_var = torch.exp(-log_var)
        nll = 0.5 * ((target - mean) ** 2 * inv_var + log_var).mean(dim=-1)
        penalty = self.bound_coef * (max_log_var.sum() - min_log_var.sum())
        return nll.mean() + penalty
