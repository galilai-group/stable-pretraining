"""SACReg: the sliced Gaussian moment regularizer of λ-JEPA."""

from typing import Optional

import torch

from stable_pretraining.callbacks.queues import UnsortedQueue
from stable_pretraining.utils import all_gather

__all__ = ["SACRegLoss"]


class SACRegLoss(torch.nn.Module):
    """SACReg regularizer used in λ-JEPA :cite:`demirel2026lambda`.

    Projects the embeddings onto a random orthonormal basis of ``slice_dim``
    dimensions and computes, on the projected embeddings with mean ``μ`` and
    covariance ``Σ`` (normalized by ``N - 1``)::

        SACReg = ½ (‖μ‖² + tr(Σ + εI) - log det(Σ + εI) - d′) / d′

    Args:
        slice_dim (int, optional): Number of dimensions ``d′`` of the random
            basis. Default is 128.
        eps (float, optional): Ridge ``ε`` added to the covariance.
            Default is 1e-4.
        queue_length (int, optional): Number of previous (detached) embeddings
            kept in a FIFO queue and concatenated with the current batch.
            Default is 0 (no queue).

    Note:
        Statistics are computed in float32 over the batch gathered from all
        ranks. Pass the same ``generator`` on every rank so that all ranks
        draw the same basis. The log-determinant is taken from a QR
        factorization of the centered embeddings stacked on ``√ε I``, so it
        stays finite when the embeddings are large or collapsed.
    """

    def __init__(self, slice_dim: int = 128, eps: float = 1e-4, queue_length: int = 0):
        super().__init__()
        self.slice_dim = slice_dim
        self.eps = eps
        self.queue = UnsortedQueue(max_length=queue_length) if queue_length else None

    def forward(
        self, x: torch.Tensor, generator: Optional[torch.Generator] = None
    ) -> torch.Tensor:
        """Compute the SACReg loss.

        Args:
            x (torch.Tensor): Embeddings of shape ``[N, D]``.
            generator (torch.Generator, optional): Random generator for the
                basis. Default is the global generator.

        Returns:
            torch.Tensor: Scalar loss value.
        """
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = torch.cat(all_gather(x.float()))

            samples = x
            if self.training and self.queue is not None:
                queued = self.queue.get()
                if len(queued):
                    samples = torch.cat([x, queued])
                self.queue.append(x.detach())

            gauss = torch.randn(
                samples.size(1),
                self.slice_dim,
                device=samples.device,
                generator=generator,
            )
            try:
                q, _ = torch.linalg.qr(gauss)
            except NotImplementedError:
                # TODO(torch>=2.13): MPS has native qr; keep try/except for other backends.
                q = torch.linalg.qr(gauss.cpu()).Q.to(samples.device)
            p = samples @ q
            n, d = p.shape
            if n < 2:
                raise ValueError("SACReg needs at least two samples")
            mu = p.mean(0)
            centered = (p - mu) / (n - 1) ** 0.5
            ridge = self.eps**0.5 * torch.eye(d, device=p.device)
            # R^T R = Σ + εI, without forming the covariance.
            stacked = torch.cat([centered, ridge])
            try:
                r = torch.linalg.qr(stacked).R
            except NotImplementedError:
                # TODO(torch>=2.13): MPS has native qr; keep try/except for other backends.
                r = torch.linalg.qr(stacked.cpu()).R.to(stacked.device)
            logdet = 2 * r.diagonal().abs().log().sum()
            trace = centered.square().sum() + self.eps * d
            return 0.5 * (mu.square().sum() + trace - logdet - d) / d
