"""Maximum Entropy Coding loss (MEC)."""

import torch
import torch.nn.functional as F

from stable_pretraining.utils import all_gather

__all__ = ["MECLoss"]


def _safe_normalize(x: torch.Tensor) -> torch.Tensor:
    """L2-normalize rows without overflow or underflow at extreme magnitudes.

    ``F.normalize`` squares its input, so in fp32 rows above ``~1e19``
    overflow to a zero vector and rows below ``~1e-19`` lose their norm to
    the ``eps`` clamp. Dividing each row by its largest absolute entry first
    keeps the squares in range without changing the direction.

    Args:
        x: Tensor of shape ``[N, D]``.

    Returns:
        torch.Tensor: Row-normalized ``x``; all-zero rows stay zero.
    """
    scale = x.detach().abs().amax(dim=-1, keepdim=True)
    # Leave all-zero rows unscaled so their gradient stays that of F.normalize.
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    return F.normalize(x / scale, dim=-1)


class MECLoss(torch.nn.Module):
    """Maximum Entropy Coding objective used in MEC :cite:`liu2022self`.

    Maximizes the coding length ``log det(I + λ C)`` of the batch-wise
    cross-view correlation ``C = P Zᵀ`` between L2-normalized online
    predictions ``P`` and target projections ``Z``, with ``λ = d / (m ε)``.
    The log-determinant is approximated by a truncated Taylor expansion of
    the matrix logarithm, ``tr(Σ_{k=1}^{order} (-1)^{k+1} / k · (λC)^k)``.

    Args:
        eps (float, optional): Distortion ``ε`` of the lossy coding. Larger
            values shrink ``λ`` and keep the Taylor expansion convergent.
            Default is 64.
        order (int, optional): Number of Taylor expansion terms. Default is 4.
        symmetric (bool, optional): Use ``(C + Cᵀ) / 2`` instead of ``C``.
            ``C`` is not symmetric, so it can have complex eigenvalues on
            which the truncated series is unbounded below; the online network
            can exploit this to drive the loss to ``-∞`` while its features
            collapse. Symmetrizing keeps the eigenvalues real, where (for
            even ``order``) each eigenvalue's term is bounded above.
            Default is False, as in the paper.

    Note:
        With ``symmetric=False`` (the paper's objective) we observed this
        collapse on CIFAR-10 with ResNet-18 at batch size 256, regardless of
        learning rate, batch size or warm-up length; ``symmetric=True`` trains
        stably there.
    """

    def __init__(self, eps: float = 64.0, order: int = 4, symmetric: bool = False):
        super().__init__()
        if order < 1:
            raise ValueError(f"order must be >= 1, got {order}")
        self.eps = eps
        self.order = order
        self.symmetric = symmetric

    def lambda_inv(self, batch_size: int, dim: int) -> float:
        """Return ``1 / λ = m ε / d`` for a global batch size ``m`` and dim ``d``.

        Args:
            batch_size: Global batch size ``m`` (summed over all ranks).
            dim: Embedding dimension ``d``.

        Returns:
            float: The inverse scaling factor ``1 / λ``.
        """
        return batch_size * self.eps / dim

    def forward(
        self,
        online_pred: torch.Tensor,
        target_proj: torch.Tensor,
        lambda_inv_scale: float = 1.0,
    ) -> torch.Tensor:
        """Compute the one-directional MEC loss.

        Args:
            online_pred: Predictions from the online network, shape ``[N, D]``.
            target_proj: Projections from the target network, shape ``[N, D]``
                (expected to carry no gradient).
            lambda_inv_scale: Multiplier on ``1 / λ``. Values above 1 shrink
                ``λC`` early in training so the Taylor expansion converges;
                the reference implementation warms this from 8 down to 1.
                Default is 1.

        Returns:
            torch.Tensor: Scalar loss ``-(1/λ) · tr(log(I + λC)) / m``.

        Note:
            Under DDP both inputs are gathered from every rank, so ``m`` is the
            global batch size and every rank computes the same loss.
        """
        online_pred = torch.cat(all_gather(online_pred), dim=0)
        target_proj = torch.cat(all_gather(target_proj), dim=0)
        batch_size, dim = online_pred.shape

        # The alternating power series cancels large terms, so compute in fp32
        # with autocast off (it would otherwise run the matmuls in bf16/fp16).
        with torch.autocast(device_type=online_pred.device.type, enabled=False):
            # At least fp32 (fp64 inputs stay fp64).
            dtype = torch.promote_types(
                torch.promote_types(online_pred.dtype, target_proj.dtype), torch.float32
            )
            online_pred = _safe_normalize(online_pred.to(dtype))
            target_proj = _safe_normalize(target_proj.to(dtype))

            lambda_inv = self.lambda_inv(batch_size, dim) * lambda_inv_scale
            if not self.symmetric and dim < batch_size:
                # Cyclic invariance of trace: tr((P Z^T)^k) = tr((Z^T P)^k).
                c = (target_proj.T @ online_pred) / lambda_inv
            else:
                c = online_pred @ target_proj.T
                if self.symmetric:
                    c = (c + c.T) / 2
                c = c / lambda_inv

            # Accumulate only the scalar trace, halving matrix products via
            # tr(C^k) = <C^(k - m), (C^m)^T>_F for k > m = ceil(order / 2).
            trace_sum = c.diagonal().sum()
            if self.order >= 2:
                half = (self.order + 1) // 2
                powers = [None, c]
                for k in range(2, half + 1):
                    pk = powers[-1] @ c
                    powers.append(pk)
                    trace_sum = trace_sum + ((-1) ** (k + 1) / k) * pk.diagonal().sum()
                pm_t = powers[half].T
                for k in range(half + 1, self.order + 1):
                    trace_sum = (
                        trace_sum
                        + ((-1) ** (k + 1) / k) * (powers[k - half] * pm_t).sum()
                    )

            return -lambda_inv * trace_sum / batch_size
