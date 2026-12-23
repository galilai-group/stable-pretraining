"""Hard negative contrastive loss (HCL)."""

import math

import torch
import torch.nn.functional as F

from stable_pretraining.losses.joint_embedding import _gather_paired_views

__all__ = ["HCLLoss"]


class HCLLoss(torch.nn.Module):
    r"""Hard negative contrastive loss (Robinson et al., ICLR 2021).

    For anchor :math:`i` with positive :math:`p(i)`, similarities
    :math:`s_{ik} = z_i^\top z_k / t` of L2-normalised projections and
    :math:`N` negatives :math:`k`:

    .. math::

        R_i = N \frac{\sum_k e^{(1+\beta) s_{ik}}}{\sum_k e^{\beta s_{ik}}},
        \qquad
        N_g = \max\left(\frac{R_i - \tau^+ N e^{s_{ip(i)}}}{1 - \tau^+},\;
        N e^{-1/t}\right),

        \ell_i = -\log \frac{e^{s_{ip(i)}}}{e^{s_{ip(i)}} + N_g}.

    This matches ``criterion(..., estimator="hard")`` of the official
    implementation (https://github.com/joshr17/HCL), but is evaluated with
    ``logsumexp`` and a per-row shift so that it cannot overflow at low
    temperatures (the official code exponentiates ``s / t`` directly).
    ``beta=0`` recovers Debiased Contrastive Learning, and ``beta=0,
    tau_plus=0`` recovers :class:`NTXEntLoss` exactly. Under DDP the negatives
    span all ranks, exactly as in :class:`NTXEntLoss`.

    Args:
        temperature (float, optional): Softmax temperature :math:`t`.
            Default is 0.5.
        beta (float, optional): Hardness concentration :math:`\beta \ge 0`;
            larger values focus on harder negatives, 0 weights all negatives
            uniformly. Default is 1.0.
        tau_plus (float, optional): Class prior :math:`\tau^+ \in [0, 1)`: the
            assumed probability that a random negative shares the anchor's
            (unknown) class; 0 disables debiasing. Default is 0.1.

    Note:
        Introduced in :cite:`robinson2021contrastive`.
    """

    def __init__(
        self, temperature: float = 0.5, beta: float = 1.0, tau_plus: float = 0.1
    ):
        super().__init__()
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        if beta < 0:
            raise ValueError(f"beta must be >= 0, got {beta}")
        if not 0 <= tau_plus < 1:
            raise ValueError(f"tau_plus must be in [0, 1), got {tau_plus}")
        self.temperature = temperature
        self.beta = beta
        self.tau_plus = tau_plus

    def forward(self, z_i: torch.Tensor, z_j: torch.Tensor) -> torch.Tensor:
        """Compute the HCL loss for two batches of paired views.

        Args:
            z_i (torch.Tensor): Projections of the first view, shape ``[N, D]``.
            z_j (torch.Tensor): Projections of the second view, shape ``[N, D]``.

        Returns:
            torch.Tensor: Scalar loss averaged over the ``2N`` local anchors.
        """
        if z_i.ndim != 2 or z_i.shape != z_j.shape:
            raise ValueError(
                "z_i and z_j must both have shape [N, D], got "
                f"{tuple(z_i.shape)} and {tuple(z_j.shape)}"
            )

        anchors, candidates, positives, not_neg = _gather_paired_views(z_i, z_j)
        num_neg = candidates.size(0) - 2
        if num_neg < 1:
            raise ValueError("HCLLoss needs at least 2 samples to form negatives")

        anchors = F.normalize(anchors, dim=-1)
        candidates = F.normalize(candidates, dim=-1)
        sim = anchors @ candidates.T / self.temperature
        local_idx = torch.arange(anchors.size(0), device=anchors.device)
        pos = sim[local_idx, positives]
        not_neg[local_idx, positives] = True

        # Masking must happen after scaling: with beta=0, 0 * -inf would be NaN.
        log_reweighted_neg = (
            math.log(num_neg)
            + torch.logsumexp(
                ((1 + self.beta) * sim).masked_fill(not_neg, -torch.inf), dim=-1
            )
            - torch.logsumexp(
                (self.beta * sim).masked_fill(not_neg, -torch.inf), dim=-1
            )
        )

        # The loss is invariant to the shift, so it can be treated as a constant.
        shift = torch.maximum(pos, log_reweighted_neg).detach()
        pos_exp = torch.exp(pos - shift)
        neg_exp = torch.exp(log_reweighted_neg - shift)
        n_g = (neg_exp - self.tau_plus * num_neg * pos_exp) / (1 - self.tau_plus)
        n_g = torch.maximum(n_g, num_neg * torch.exp(-1 / self.temperature - shift))

        return (torch.log(pos_exp + n_g) + shift - pos).mean()
