"""Robust InfoNCE loss (RINCE)."""

import math
from typing import Optional

import torch
import torch.nn.functional as F

from stable_pretraining.losses import NTXEntLoss

__all__ = ["RINCELoss"]


class RINCELoss(NTXEntLoss):
    r"""Robust InfoNCE loss (RINCE) :cite:`chuang2022robust`.

    For each anchor with positive score :math:`s^+` and negative scores
    :math:`s^-_k` (cosine similarities divided by ``temperature``), the loss is

    .. math::
        \mathcal{L} = -\frac{e^{q s^+}}{q}
        + \frac{\big(\lambda (e^{s^+} + \sum_k e^{s^-_k})\big)^q}{q}.

    ``q -> 0`` recovers InfoNCE (up to a constant); ``q = 1`` gives the fully
    symmetric, noise-robust form. Positives, the self-mask and the cross-rank
    negatives are handled exactly as in :class:`NTXEntLoss` (2N anchors per rank,
    negatives gathered from every rank under DDP).

    Args:
        temperature (float, optional): Temperature applied to the cosine
            similarities. Default is 0.5 (the paper's CIFAR-10 setting).
        q (float, optional): Robustness exponent in ``(0, 1]``. Default is 0.1
            (paper's SimCLR/ImageNet setting and the official code default).
        lam (float, optional): Weight ``lambda`` on the partition term. Default is
            0.01 (the paper uses 0.01 for all vision experiments).
    """

    def __init__(
        self,
        temperature: float = 0.5,
        q: float = 0.1,
        lam: float = 0.01,
    ):
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if not 0 < q <= 1:
            raise ValueError("q must be in (0, 1]")
        if lam <= 0:
            raise ValueError("lam must be positive")

        super().__init__(temperature=temperature)
        self.q = q
        self.lam = lam

    def _compute(
        self,
        anchors: torch.Tensor,
        candidates: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        logit_scale: Optional[torch.Tensor | float] = None,
    ) -> torch.Tensor:
        temperature = self.temperature if logit_scale is None else logit_scale

        anchors = F.normalize(anchors, dim=-1)
        candidates = F.normalize(candidates, dim=-1)

        # Run exp/logsumexp/expm1 in at least fp32, also under autocast.
        logits = anchors @ candidates.T
        logits = logits.to(torch.promote_types(logits.dtype, torch.float32))
        logits = logits / temperature

        if mask is not None:
            logits = logits.masked_fill(mask, -torch.inf)

        # Positive logit for each anchor
        pos = logits.gather(1, targets.unsqueeze(1)).squeeze(1)

        # Center at the positive before logsumexp to preserve small differences.
        log_s = torch.logsumexp(logits - pos[:, None], dim=1)
        delta = self.q * (math.log(self.lam) + log_s)

        # Factoring out the larger exponential keeps expm1 in its safe range.
        positive = delta >= 0
        base = self.q * pos + torch.where(positive, delta, 0)
        difference = torch.expm1(torch.where(positive, -delta, delta))
        loss = torch.exp(base) * torch.where(positive, -difference, difference) / self.q
        return loss.mean()
