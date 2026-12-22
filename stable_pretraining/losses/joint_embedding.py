"""Joint embedding SSL losses.

This module contains joint embedding methods that learn to embed different views
of the same image close together in representation space. Includes both contrastive
(NTXentLoss) and non-contrastive (BYOL, VICReg, Barlow Twins, CPLearn, SACReg, TWIST) methods.
"""

import math
from typing import Literal, Optional, Sequence

import torch
import torch.nn.functional as F

from ..callbacks.queues import UnsortedQueue
from ..utils import all_gather, all_reduce, get_rank, get_world_size
from .utils import off_diagonal, VCRegLoss


class BYOLLoss(torch.nn.Module):
    """Normalized MSE objective used in BYOL :cite:`grill2020bootstrap`.

    Computes the mean squared error between L2-normalized online predictions
    and L2-normalized target projections.
    """

    def forward(
        self, online_pred: torch.Tensor, target_proj: torch.Tensor
    ) -> torch.Tensor:
        """Compute BYOL loss.

        Args:
            online_pred: Predictions from the online network predictor.
            target_proj: Projections from the target network (no gradient).

        Returns:
            torch.Tensor: Scalar loss value.
        """
        online_pred = F.normalize(online_pred, dim=-1, p=2)
        target_proj = F.normalize(target_proj, dim=-1, p=2)
        loss = 2 - 2 * (online_pred * target_proj).sum(dim=-1)
        return loss.mean()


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
            c = online_pred @ target_proj.T
            if self.symmetric:
                c = (c + c.T) / 2
            c = c / lambda_inv

            power = c
            series = c
            for k in range(2, self.order + 1):
                power = power @ c
                series = series + ((-1) ** (k + 1) / k) * power

            return -lambda_inv * torch.trace(series) / batch_size


class MSFLoss(torch.nn.Module):
    """Mean-shift objective used in MSF :cite:`koohpayegani2021mean`.

    Pulls each L2-normalized online prediction toward the ``topk`` nearest
    neighbours of its target in a memory bank of past target projections.
    With ``topk=1`` and the target in the bank, this equals :class:`BYOLLoss`.

    Args:
        topk (int, optional): Number of nearest neighbours. Default is 5.
    """

    def __init__(self, topk: int = 5):
        super().__init__()
        self.topk = topk

    def forward(
        self, online_pred: torch.Tensor, target_proj: torch.Tensor, bank: torch.Tensor
    ) -> torch.Tensor:
        """Compute MSF loss.

        Args:
            online_pred: Predictions from the online network predictor.
            target_proj: Projections from the target network (no gradient).
            bank: Memory bank of past target projections, including ``target_proj``.

        Returns:
            torch.Tensor: Scalar loss value.
        """
        online_pred = F.normalize(online_pred.float(), dim=-1, p=2)
        target_proj = F.normalize(target_proj.float(), dim=-1, p=2)
        bank = F.normalize(bank.float(), dim=-1, p=2)
        idx = (target_proj @ bank.T).topk(min(self.topk, len(bank)), dim=1).indices
        loss = 2 - 2 * (online_pred.unsqueeze(1) * bank[idx]).sum(dim=-1)
        return loss.mean()


class VICRegLoss(torch.nn.Module):
    """SSL objective used in VICReg :cite:`bardes2021vicreg`.

    Args:
        sim_coeff (float, optional): The weight of the similarity loss (attractive term).
            Default is 25.
        std_coeff (float, optional): The weight of the standard deviation loss.
            Default is 25.
        cov_coeff (float, optional): The weight of the covariance loss.
            Default is 1.
        epsilon (float, optional): Small value to avoid division by zero.
            Default is 1e-4.
    """

    def __init__(
        self,
        sim_coeff: float = 25,
        std_coeff: float = 25,
        cov_coeff: float = 1,
        epsilon: float = 1e-4,
    ):
        super().__init__()
        self.sim_coeff = sim_coeff
        self.vcreg_loss = VCRegLoss(std_coeff, cov_coeff, epsilon)

    def forward(self, z_i, z_j):
        """Compute the loss of the VICReg model.

        Args:
            z_i (torch.Tensor): Latent representation of the first augmented view of the batch.
            z_j (torch.Tensor): Latent representation of the second augmented view of the batch.

        Returns:
            float: The computed loss.
        """
        repr_loss = F.mse_loss(z_i, z_j)

        loss = self.sim_coeff * repr_loss + self.vcreg_loss(z_i) + self.vcreg_loss(z_j)
        return loss


class CorInfoMaxLoss(torch.nn.Module):
    """SSL objective used in CorInfoMax :cite:`ozsoy2022corinfomax`.

    Agreement and running-covariance log-determinant objective.

    Args:
        projection_dim: Width of both projected views.
        sim_coeff: Weight of the mean squared agreement loss.
        cov_coeff: Weight of the covariance log-determinant loss.
        mean_momentum: Weight of the previous running mean, in ``[0, 1)``.
        covariance_momentum: Weight of the previous covariance, in ``[0, 1)``.
        initial_covariance: Positive initial covariance diagonal.
        epsilon: Minimum positive diagonal regularizer inside the determinant.
            Raised to a covariance-scale roundoff floor when necessary.
        normalize: L2-normalize projections before both objective terms.
        statistics_dtype: Float64 (reference default) or float32 running state.

    Note:
        Current statistics remain differentiable; only retained history is
        detached. Evaluation computes candidate statistics without storing them.
        DDP gathers global projections and requires equal local batch sizes and
        synchronized calls. History is checkpointed as persistent buffers.
        Explicit ``.float()`` changes the statistics precision; ``.half()`` and
        ``.bfloat16()`` history are unsupported. Use mixed precision instead.
        The determinant regularizer is at least machine epsilon times the
        projection width times the covariance infinity norm (detached). This
        keeps large, rank-deficient covariances numerically positive definite
        in float32; the retained covariance does not include this regularizer.
    """

    def __init__(
        self,
        projection_dim: int,
        sim_coeff: float = 250.0,
        cov_coeff: float = 1.0,
        mean_momentum: float = 0.01,
        covariance_momentum: float = 0.01,
        initial_covariance: float = 1.0,
        epsilon: float = 1e-8,
        normalize: bool = True,
        statistics_dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__()
        if not isinstance(projection_dim, int) or projection_dim < 1:
            raise ValueError("projection_dim must be a positive integer")
        for name, value in (("sim_coeff", sim_coeff), ("cov_coeff", cov_coeff)):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for name, value in (
            ("mean_momentum", mean_momentum),
            ("covariance_momentum", covariance_momentum),
        ):
            if not 0 <= value < 1:
                raise ValueError(f"{name} must be in [0, 1)")
        for name, value in (
            ("initial_covariance", initial_covariance),
            ("epsilon", epsilon),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if statistics_dtype not in (torch.float32, torch.float64):
            raise ValueError("statistics_dtype must be torch.float32 or torch.float64")
        self.projection_dim = projection_dim
        self.sim_coeff = sim_coeff
        self.cov_coeff = cov_coeff
        self.mean_momentum = mean_momentum
        self.covariance_momentum = covariance_momentum
        self.epsilon = epsilon
        self.normalize = normalize
        for view in (1, 2):
            self.register_buffer(
                f"mean_{view}", torch.zeros(projection_dim, dtype=statistics_dtype)
            )
            self.register_buffer(
                f"covariance_{view}",
                initial_covariance * torch.eye(projection_dim, dtype=statistics_dtype),
            )

    def forward(self, z_i: torch.Tensor, z_j: torch.Tensor) -> torch.Tensor:
        """Compute the objective and retain detached history during training.

        Args:
            z_i: Raw first-view projections, shape ``[N, projection_dim]``.
            z_j: Paired second-view projections, with matching shape and dtype.

        Returns:
            Scalar weighted CorInfoMax loss.

        Raises:
            ValueError: Inputs or running-state precision are incompatible.
        """
        if (
            z_i.ndim != 2
            or z_j.shape != z_i.shape
            or z_i.shape[0] == 0
            or z_i.shape[1] != self.projection_dim
        ):
            raise ValueError("Expected matching nonempty [N, projection_dim] views")
        if (
            not z_i.is_floating_point()
            or z_i.dtype != z_j.dtype
            or z_i.device != z_j.device
            or z_i.device != self.mean_1.device
        ):
            raise ValueError("Views must have matching floating dtype and loss device")
        dtype = self.mean_1.dtype
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("CorInfoMax history requires float32 or float64; use AMP")
        if get_world_size() > 1:
            shape = torch.tensor(z_i.shape, device=z_i.device)
            if any(not torch.equal(shape, other) for other in all_gather(shape)):
                raise ValueError("CorInfoMax DDP requires equal local view shapes")
            z_i = torch.cat(all_gather(z_i), dim=0)
            z_j = torch.cat(all_gather(z_j), dim=0)

        # Autocast must not lower the precision of covariance matrix products.
        with torch.autocast(device_type=z_i.device.type, enabled=False):
            if z_i.dtype in (torch.float16, torch.bfloat16):
                z_i, z_j = z_i.float(), z_j.float()
            if self.normalize:
                z_i, z_j = F.normalize(z_i, dim=-1), F.normalize(z_j, dim=-1)
            similarity = F.mse_loss(z_i, z_j)
            identity = torch.eye(self.projection_dim, device=z_i.device, dtype=dtype)
            updates = []
            determinants = []
            for view, z in enumerate((z_i, z_j), start=1):
                old_mean = getattr(self, f"mean_{view}")
                old_covariance = getattr(self, f"covariance_{view}")
                mean = self.mean_momentum * old_mean + (
                    1 - self.mean_momentum
                ) * z.mean(dim=0).to(dtype)
                centered = z.to(dtype) - mean
                covariance = self.covariance_momentum * old_covariance + (
                    1 - self.covariance_momentum
                ) * (centered.T @ centered / z.shape[0])
                # A fixed epsilon can round away for large, low-rank covariances.
                scale = covariance.detach().abs().sum(dim=-1).amax()
                regularizer = (
                    torch.finfo(dtype).eps * self.projection_dim * scale
                ).clamp_min(self.epsilon)
                determinants.append(torch.logdet(covariance + regularizer * identity))
                updates.append((mean, covariance))
            covariance_loss = -sum(determinants) / self.projection_dim
            loss = self.sim_coeff * similarity + self.cov_coeff * covariance_loss

        if self.training:
            for view, (mean, covariance) in enumerate(updates, start=1):
                # Replacing buffers preserves tensors saved by the current graph.
                setattr(self, f"mean_{view}", mean.detach().clone())
                setattr(self, f"covariance_{view}", covariance.detach().clone())
        return loss


class VIbCRegLoss(torch.nn.Module):
    """SSL objective used in VIbCReg :cite:`lee2021vibcreg`.

    Keeps VICReg's invariance and variance terms but replaces the covariance
    penalty with a feature-decorrelation term computed on the normalized
    (correlation) matrix, which makes it independent of the feature scale.

    Args:
        sim_coeff (float, optional): The weight of the similarity loss (attractive term).
            Default is 25.
        std_coeff (float, optional): The weight of the standard deviation loss.
            Default is 25.
        cov_coeff (float, optional): The weight of the feature decorrelation loss.
            Default is 200.
        epsilon (float, optional): Small value to avoid division by zero.
            Default is 1e-4.

    Note:
        Follows the solo-learn implementation behind the reference VIbCReg
        results: the per-view variance terms are summed, not averaged as in
        :class:`VICRegLoss`, and the decorrelation term is the mean of the
        squared off-diagonal correlations over all ``D * D`` entries.

        Under DDP, the variance and decorrelation statistics are computed on the
        global batch: embeddings are all-gathered across GPUs (with gradients)
        before these terms, so every rank sees the same values. The invariance
        term is computed on each GPU's local batch.
    """

    def __init__(
        self,
        sim_coeff: float = 25,
        std_coeff: float = 25,
        cov_coeff: float = 200,
        epsilon: float = 1e-4,
    ):
        super().__init__()
        self.sim_coeff = sim_coeff
        self.std_coeff = std_coeff
        self.cov_coeff = cov_coeff
        self.epsilon = epsilon

    def forward(self, z_i, z_j):
        """Compute the loss of the VIbCReg model.

        Args:
            z_i (torch.Tensor): Latent representation of the first augmented view of the batch.
            z_j (torch.Tensor): Latent representation of the second augmented view of the batch.

        Returns:
            torch.Tensor: The computed loss.
        """
        repr_loss = F.mse_loss(z_i, z_j)

        z_i = torch.cat(all_gather(z_i), 0)
        z_j = torch.cat(all_gather(z_j), 0)
        std_loss = self._variance(z_i) + self._variance(z_j)
        cov_loss = self._decorrelation(z_i) + self._decorrelation(z_j)

        return (
            self.sim_coeff * repr_loss
            + self.std_coeff * std_loss
            + self.cov_coeff * cov_loss
        )

    def _variance(self, z: torch.Tensor) -> torch.Tensor:
        std = torch.sqrt(z.var(dim=0) + self.epsilon)
        return F.relu(1 - std).mean()

    @staticmethod
    def _decorrelation(z: torch.Tensor) -> torch.Tensor:
        z = F.normalize(z - z.mean(dim=0), p=2, dim=0)
        corr = z.T @ z
        return off_diagonal(corr).pow(2).sum() / corr.numel()


class BarlowTwinsLoss(torch.nn.Module):
    """SSL objective used in Barlow Twins :cite:`zbontar2021barlow`.

    Args:
        lambd (float, optional): The weight of the off-diagonal terms in the loss.
            Default is 5e-3.
    """

    def __init__(self, lambd: float = 5e-3):
        super().__init__()
        self.lambd = lambd

    @staticmethod
    def _normalize(z: torch.Tensor) -> torch.Tensor:
        """Standardize along the batch dimension (zero mean, unit std)."""
        return (z - z.mean(dim=0)) / (z.std(dim=0) + 1e-5)

    def forward(self, z_i, z_j):
        """Compute the loss of the Barlow Twins model.

        Args:
            z_i (torch.Tensor): Latent representation of the first augmented view of the batch.
            z_j (torch.Tensor): Latent representation of the second augmented view of the batch.

        Returns:
            float: The computed loss.
        """
        c = self._normalize(z_i).T @ self._normalize(
            z_j
        )  # normalize along the batch dimension
        # Normalize by the GLOBAL batch size, then sum the per-rank partial
        # cross-correlation matrices. In a single process get_world_size() == 1
        # and all_reduce is a no-op, so this is identical to the previous
        # ``c / z_i.size(0)``; under DDP it recovers the true global
        # cross-correlation (matching the reference Barlow Twins
        # implementation), whereas the old ``all_reduce(c)`` discarded its
        # result and was a silent no-op.
        c = c / (z_i.size(0) * get_world_size())
        c = all_reduce(c)

        on_diag = (torch.diagonal(c) - 1).pow(2).sum()
        off_diag = off_diagonal(c).pow(2).sum()
        loss = on_diag + self.lambd * off_diag
        return loss


class SwAVLoss(torch.nn.Module):
    """Computes the SwAV loss, optionally using a feature queue.

    This loss function contains the core components of the SwAV algorithm, including
    the Sinkhorn-Knopp algorithm for online clustering and the swapped-prediction
    contrastive task.

    Args:
        temperature (float, optional): The temperature scaling factor for the softmax
            in the swapped prediction task. Default is 0.1.
        sinkhorn_iterations (int, optional): The number of iterations for the
            Sinkhorn-Knopp algorithm. Default is 3.
        epsilon (float, optional): A small value for numerical stability in the
            Sinkhorn-Knopp algorithm. Default is 0.05.

    Note:
        Introduced in the SwAV paper :cite:`caron2020unsupervised`.
    """

    def __init__(
        self,
        temperature: float = 0.1,
        sinkhorn_iterations: int = 3,
        epsilon: float = 0.05,
    ):
        super().__init__()
        self.temperature = temperature
        self.sinkhorn_iterations = sinkhorn_iterations
        self.epsilon = epsilon

    def forward(self, proj1, proj2, prototypes, queue_feats=None):
        """Compute the SwAV loss.

        Args:
        proj1 (torch.Tensor): Raw projections of the first view.
        proj2 (torch.Tensor): Raw projections of the second view.
        prototypes (torch.nn.Module): The prototype vectors.
        queue_feats (torch.Tensor, optional): Raw features from the queue.
        """
        proj1 = F.normalize(proj1, dim=1, p=2)
        proj2 = F.normalize(proj2, dim=1, p=2)
        if queue_feats is not None:
            queue_feats = F.normalize(queue_feats, dim=1, p=2)

        with torch.no_grad():
            w = prototypes.weight.data.clone()
            w = F.normalize(w, dim=1, p=2)
            prototypes.weight.copy_(w)

        scores1 = prototypes(proj1)
        scores2 = prototypes(proj2)

        with torch.no_grad():
            if queue_feats is not None:
                combined_feats = torch.cat([proj1, proj2, queue_feats])
                combined_scores = prototypes(combined_feats)
                all_q = self.sinkhorn(combined_scores)
                q1 = all_q[: proj1.shape[0]]
                q2 = all_q[proj1.shape[0] : proj1.shape[0] * 2]
            else:
                batch_scores = torch.cat([scores1, scores2])
                all_q = self.sinkhorn(batch_scores)
                q1, q2 = all_q.chunk(2)

        loss = self.swapped_prediction(scores1, q2) + self.swapped_prediction(
            scores2, q1
        )
        return loss / 2.0

    def swapped_prediction(self, scores, q):
        """Computes the cross-entropy loss for the swapped prediction task."""
        scores = scores.float()
        loss = -torch.mean(
            torch.sum(q * F.log_softmax(scores / self.temperature, dim=1), dim=1)
        )
        return loss

    @torch.no_grad()
    def sinkhorn(self, scores):
        """Applies the Sinkhorn-Knopp algorithm."""
        scores = scores.float()
        Q = torch.exp(scores / self.epsilon).T
        Q /= torch.sum(Q)
        K, B = Q.shape
        r = torch.ones(K, device=Q.device) / K
        c = torch.ones(B, device=Q.device) / B
        for _ in range(self.sinkhorn_iterations):
            u = torch.sum(Q, dim=1)
            Q *= (r / u).unsqueeze(1)
            Q *= (c / torch.sum(Q, dim=0)).unsqueeze(0)
        return (Q / torch.sum(Q, dim=0, keepdim=True)).T


class CPLearnLoss(torch.nn.Module):
    """SSL objective used in CPLearn :cite:`sansone2025collapse`.

    Combines an invariance term, the cross-entropy between the code assignments
    ``P`` and ``P'`` of two views, with a prior-matching term that pulls the
    batch-averaged assignment towards the uniform prior ``q`` over the ``c``
    dictionary codes (Eq. 2 of the paper)::

        L = beta * CE(P, P') + prior(mean_i P_i, q)

    The inputs are the logits produced by
    :class:`~stable_pretraining.methods.cplearn.CPLearnProjector`. No
    stop-gradient is used: gradients flow through both views. :meth:`terms`
    returns the two terms alongside the loss for logging.

    Note:
        The paper and the official code (https://github.com/emsansone/CPLearn)
        disagree on several points. The defaults follow the official code,
        which produced the reported results:

        - ``prior``: Eq. 2 and Algorithm 1 use ``CE(q, mean P)``. Appendix N
          reports that, with the larger ImageNet-100 backbone, this term
          becomes infinite when codes are unused early in training
          (``log 0``) and replaces it with the reverse ``KL(mean P || q)``.
          The official code uses the reverse KL for every experiment, CIFAR
          included. ``"reverse_kl"`` is the default and ``"ce"`` gives Eq. 2.
        - ``symmetric``: Eq. 2 is one-directional (``P`` is the target and the
          prior only sees the first view) and the paper never symmetrizes it.
          The official code averages both directions, each with its own prior
          term. ``True`` (default) matches the official code and ``False``
          matches Eq. 2.
        - ``gather_distributed``: the paper does not say whether the batch
          mean in the prior term spans all GPUs. The official code uses the
          local batch, which is the default. ``True`` estimates the mean over
          the global batch with an autograd-aware all-gather.

    Args:
        beta (float, optional): Weight of the invariance term. Default is 1.0,
            the value selected for ResNet-18 on CIFAR-10 (Appendix L). ResNet-8
            used 0.05-0.5 depending on the dictionary size (Table 7) and
            ViT-S on ImageNet-100 used 0.25 (Appendix M). Too large a value
            leads to cluster collapse (Table 9).
        prior (str, optional): ``"reverse_kl"`` for ``KL(mean P || q)`` or
            ``"ce"`` for ``CE(q, mean P)``. Default is ``"reverse_kl"``.
        symmetric (bool, optional): Average the loss over both directions.
            Default is True.
        gather_distributed (bool, optional): Compute the batch mean of the
            prior term over all ranks. Default is False.
    """

    def __init__(
        self,
        beta: float = 1.0,
        prior: str = "reverse_kl",
        symmetric: bool = True,
        gather_distributed: bool = False,
    ):
        super().__init__()
        if prior not in ("reverse_kl", "ce"):
            raise ValueError(f"prior must be 'reverse_kl' or 'ce', got {prior!r}")
        self.beta = beta
        self.prior = prior
        self.symmetric = symmetric
        self.gather_distributed = gather_distributed

    def _log_mean_prob(self, log_p: torch.Tensor) -> torch.Tensor:
        """Log of the batch-averaged assignment probabilities, shape ``[c]``."""
        log_sum = torch.logsumexp(log_p, dim=0)
        n = torch.tensor(float(log_p.size(0)), device=log_p.device)
        if self.gather_distributed:
            # Single process: both collectives are no-ops.
            log_sum = torch.logsumexp(torch.stack(all_gather(log_sum)), dim=0)
            n = all_reduce(n)
        return log_sum - n.log()

    def _prior_loss(self, log_p: torch.Tensor) -> torch.Tensor:
        """Prior-matching term between the batch-mean assignment and uniform."""
        log_mean = self._log_mean_prob(log_p)
        if self.prior == "ce":
            # CE(q, mean P) with q_j = 1/c.
            return -log_mean.mean()
        # KL(mean P || q) with q_j = 1/c.
        return (log_mean.exp() * (log_mean + math.log(log_mean.numel()))).sum()

    @staticmethod
    def _cross_entropy(log_p_target: torch.Tensor, log_p: torch.Tensor) -> torch.Tensor:
        """Batch-mean cross-entropy ``CE(P_target, P)`` from log-probabilities."""
        return -(log_p_target.exp() * log_p).sum(dim=-1).mean()

    def terms(
        self, logits_1: torch.Tensor, logits_2: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Compute the CPLearn loss together with its two terms, for logging.

        Args:
            logits_1 (torch.Tensor): Code logits of the first view, shape ``[N, c]``.
            logits_2 (torch.Tensor): Code logits of the second view, shape ``[N, c]``.

        Returns:
            dict[str, torch.Tensor]: Scalars ``"loss"`` (``beta * invariance +
            prior``), ``"invariance"`` and ``"prior"``. With ``symmetric=True``
            both terms are averaged over the two directions.
        """
        # Large dictionaries and mixed precision: work in float32.
        log_p1 = F.log_softmax(logits_1.float(), dim=-1)
        log_p2 = F.log_softmax(logits_2.float(), dim=-1)
        invariance = self._cross_entropy(log_p1, log_p2)
        prior = self._prior_loss(log_p1)
        if self.symmetric:
            invariance = 0.5 * (invariance + self._cross_entropy(log_p2, log_p1))
            prior = 0.5 * (prior + self._prior_loss(log_p2))
        return {
            "loss": self.beta * invariance + prior,
            "invariance": invariance,
            "prior": prior,
        }

    def forward(self, logits_1: torch.Tensor, logits_2: torch.Tensor) -> torch.Tensor:
        """Compute the CPLearn loss.

        Args:
            logits_1 (torch.Tensor): Code logits of the first view, shape ``[N, c]``.
            logits_2 (torch.Tensor): Code logits of the second view, shape ``[N, c]``.

        Returns:
            torch.Tensor: Scalar loss value.
        """
        return self.terms(logits_1, logits_2)["loss"]


class InfoNCELoss(torch.nn.Module):
    """InfoNCE contrastive loss (one-directional).

    This module computes the cross-entropy loss between anchor embeddings
    and a set of candidate embeddings, given the ground-truth targets. It
    forms the core mathematical operation for losses like those in CLIP
    and SimCLR.

    Args:
        temperature (float, optional): The temperature scaling factor.
            Default is 0.07.
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def _compute(
        self,
        anchors: torch.Tensor,
        candidates: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        logit_scale: Optional[torch.Tensor | float] = None,
    ) -> torch.Tensor:
        logit_scale = self.temperature if logit_scale is None else logit_scale

        # ``_compute`` is a pure local ``anchors @ candidates.T`` cross-entropy.
        # Cross-GPU gathering of ``candidates`` (and the matching rank-offset of
        # ``targets`` / ``mask``) is the caller's responsibility — see
        # ``NTXEntLoss.forward`` / ``CLIPLoss.forward`` — so anchors stay local
        # while candidates may span all ranks.
        anchors = F.normalize(anchors, dim=-1)
        candidates = F.normalize(candidates, dim=-1)

        logits = (anchors @ candidates.T) / logit_scale

        if mask is not None:
            logits = logits.masked_fill(mask, -torch.inf)

        return F.cross_entropy(logits, targets)

    def forward(
        self,
        anchors: torch.Tensor,
        candidates: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        logit_scale: Optional[torch.Tensor | float] = None,
    ) -> torch.Tensor:
        """Computes the contrastive loss.

        Args:
            anchors (torch.Tensor): The primary set of embeddings (queries) of shape `[N, D]`.
            candidates (torch.Tensor): The set of embeddings to contrast against (keys)
                of shape `[M, D]`.
            targets (torch.Tensor): A 1D tensor of ground-truth indices of shape `[N]`,
                where `targets[i]` is the index of the positive candidate for `anchors[i]`.
            mask (torch.Tensor, optional): A boolean mask of shape `[N, M]` to exclude
                certain anchor-candidate pairs from the loss calculation. Values set to
                `True` will be ignored.
            logit_scale (torch.Tensor | float, optional): The temperature scaling factor.
                Default is `self.temperature`.

        Returns:
            torch.Tensor: A scalar loss value.
        """
        return self._compute(anchors, candidates, targets, mask, logit_scale)


def _gather_paired_views(z_i: torch.Tensor, z_j: torch.Tensor):
    """Anchors, global candidates, positive indices and self-mask for two views.

    The local anchors ``[z_i; z_j]`` are scored against the candidates gathered
    from every process (autograd-aware), so each anchor is contrasted against
    the global set of negatives. The positive indices and the self-mask are
    offset by ``rank`` so they point at the right rows of the global candidate
    set. In a single process the gather is a no-op and the offset is zero.

    Args:
        z_i (torch.Tensor): First view, shape ``[N, D]``.
        z_j (torch.Tensor): Second view, shape ``[N, D]``.

    Returns:
        tuple: ``(anchors [2N, D], candidates [2N * W, D], positives [2N],
        self_mask [2N, 2N * W])``, where ``positives[a]`` is the column of
        anchor ``a``'s other view and ``self_mask`` is ``True`` only at each
        anchor's own copy.
    """
    anchors = torch.cat([z_i, z_j], dim=0)  # local: [2N, D]
    candidates = torch.cat(all_gather(anchors), dim=0)  # global: [2N * W, D]

    two_n = anchors.size(0)
    offset = get_rank() * two_n  # where this rank's block sits in `candidates`
    device = z_i.device

    # Positive of local anchor a is its other view; in the global candidate
    # block for this rank that is index ``offset + (a + N) % 2N``.
    local_idx = torch.arange(two_n, device=device)
    n = z_i.size(0)
    positives = offset + (local_idx + n) % two_n

    # Exclude only the anchor's own copy (global index ``offset + a``) — not
    # its positive.
    self_mask = torch.zeros(two_n, candidates.size(0), dtype=torch.bool, device=device)
    self_mask[local_idx, offset + local_idx] = True
    return anchors, candidates, positives, self_mask


class NTXEntLoss(InfoNCELoss):
    """Normalized temperature-scaled cross entropy loss.

    Introduced in the SimCLR paper :cite:`chen2020simple`.
    Also used in MoCo :cite:`he2020momentum`.

    Args:
        temperature (float, optional): The temperature scaling factor.
            Default is 0.5.
    """

    def __init__(self, temperature: float = 0.5):
        super().__init__(temperature=temperature)

    def forward(self, z_i: torch.Tensor, z_j: torch.Tensor) -> torch.Tensor:
        """Compute the NT-Xent loss.

        Under DDP the negatives span **all** ranks: the local anchors
        (``[z_i; z_j]``) are scored against the candidates gathered from every
        process, with ``targets`` / the self-mask offset by ``rank`` so each
        anchor's positive (its other view) and self-exclusion point at the right
        rows of the global candidate set. In a single process this reduces
        exactly to the classic SimCLR formulation (``rank == 0``,
        ``world_size == 1``, gather is a no-op).

        Args:
            z_i (torch.Tensor): Latent representation of the first augmented view of the batch.
            z_j (torch.Tensor): Latent representation of the second augmented view of the batch.

        Returns:
            float: The computed contrastive loss.
        """
        anchors, candidates, targets, mask = _gather_paired_views(z_i, z_j)
        return self._compute(anchors, candidates, targets, mask=mask)


class _PolyViewLoss(InfoNCELoss):
    """Shared view handling for the poly-view losses of :cite:`shidani2024polyview`.

    Subclasses take ``M >= 2`` views of shape ``[K, D]`` and flatten them to an
    ``[M * K, D]`` layout where row ``r`` is view ``r // k`` of sample ``r % k``.
    """

    def _stack_views(self, views: Sequence[torch.Tensor]) -> torch.Tensor:
        """Validate ``M`` views of shape ``[K, D]`` and stack them L2-normalized.

        Args:
            views (Sequence[torch.Tensor]): ``M >= 2`` tensors of shape ``[K, D]``.

        Returns:
            torch.Tensor: Normalized views of shape ``[M, K, D]``.
        """
        if len(views) < 2:
            raise ValueError(
                f"{type(self).__name__} needs at least 2 views, got {len(views)}"
            )
        if any(v.shape != views[0].shape for v in views):
            raise ValueError("All views must have the same shape [K, D]")
        return F.normalize(torch.stack(list(views)), dim=-1)

    @staticmethod
    def _same_sample_mask(
        n: int, k: int, num_candidates: int, offset: int, device: torch.device
    ) -> torch.Tensor:
        """Mark candidates that come from the anchor's own sample.

        Candidates gathered from other ranks are never the same sample.

        Args:
            n (int): Number of local anchors, ``M * K``.
            k (int): Number of samples per rank.
            num_candidates (int): Number of gathered candidates, ``n * world_size``.
            offset (int): Index of this rank's block within the candidates.
            device (torch.device): Device of the returned mask.

        Returns:
            torch.Tensor: Boolean mask of shape ``[n, num_candidates]``.
        """
        rows = torch.arange(n, device=device)
        local_col = torch.arange(num_candidates, device=device) - offset
        same_rank = (local_col >= 0) & (local_col < n)
        return same_rank[None, :] & (local_col[None, :] % k == rows[:, None] % k)


class PVCLoss(_PolyViewLoss):
    """Poly-view contrastive (PVC) loss :cite:`shidani2024polyview`.

    Generalizes :class:`NTXEntLoss` from 2 to ``M`` views per sample. For every
    pair of distinct views ``(alpha, beta)`` of a sample, a cross-entropy picks
    view ``alpha`` out of all views of every *other* sample, queried by view
    ``beta``. The sample's remaining views are masked, so they never compete
    with each other. The ``M - 1`` likelihoods per held-out view are combined by
    the paper's aggregation function:

    * ``"geometric"`` (Eq. 10 and 13, Algorithm 1): mean of the log-likelihoods.
    * ``"arithmetic"`` (Eq. 9 and 12): log of the mean likelihood. Follows the
      equations, not Algorithm 1, whose arithmetic branch takes ``logsumexp``
      of the cross-entropies (a mean of *inverse* likelihoods), normalizes by
      ``log(K)`` instead of ``log(M - 1)``, and averages over targets with the
      query fixed. Eq. 14 fixes the target ``alpha`` and averages over queries
      ``beta``; unlike for ``"geometric"``, the grouping changes the result.

    Both reduce to :class:`NTXEntLoss` when ``M == 2``. Under DDP the
    negatives span all ranks, using the same rank-offset scheme as
    :class:`NTXEntLoss`.

    Args:
        temperature (float, optional): The temperature scaling factor.
            Default is 0.5.
        aggregation (str, optional): ``"geometric"`` or ``"arithmetic"``.
            Default is ``"geometric"``.
    """

    def __init__(
        self,
        temperature: float = 0.5,
        aggregation: Literal["geometric", "arithmetic"] = "geometric",
    ):
        super().__init__(temperature=temperature)
        if aggregation not in ("geometric", "arithmetic"):
            raise ValueError(
                f"aggregation must be 'geometric' or 'arithmetic', got {aggregation!r}"
            )
        self.aggregation = aggregation

    def forward(self, views: Sequence[torch.Tensor]) -> torch.Tensor:
        """Compute the poly-view contrastive loss.

        Args:
            views (Sequence[torch.Tensor]): ``M >= 2`` projections, each of
                shape ``[K, D]``. Row ``i`` of every tensor must come from the
                same sample.

        Returns:
            torch.Tensor: Scalar loss.
        """
        z = self._stack_views(views)  # [M, K, D]
        m, k = z.shape[:2]
        n = m * k
        anchors = z.reshape(n, -1)
        candidates = torch.cat(all_gather(anchors), dim=0)

        # Views are already normalized, so the logits are built here rather
        # than in _compute, which re-normalizes and takes one target per row.
        logits = anchors @ candidates.T / self.temperature  # [M * K, C]

        offset = get_rank() * n
        rows = torch.arange(n, device=z.device)
        same_sample = self._same_sample_mask(n, k, candidates.size(0), offset, z.device)
        # The negatives (views of other samples) are the same for every sibling
        # target of a query, so one masked logsumexp serves all M - 1 of them.
        lse_neg = logits.masked_fill(same_sample, -torch.inf).logsumexp(dim=-1)

        # Column s pairs view a with view (a + s) % m, so the m - 1 columns
        # visit every (query, target) pair exactly once.
        shifts = torch.arange(1, m, device=z.device)
        targets = ((rows[:, None] // k + shifts) % m) * k + rows[:, None] % k
        pos = logits.gather(1, offset + targets)  # [M * K, M - 1]
        nll = torch.logaddexp(pos, lse_neg[:, None]) - pos  # -log l, by query

        if self.aggregation == "geometric":
            return nll.mean()
        # Eq. 14 holds the target view alpha fixed and varies the query beta,
        # so file each loss under its target for the arithmetic mean. Each
        # column of ``targets`` is a permutation of the rows.
        nll = torch.zeros_like(nll).scatter(0, targets, nll)
        return (math.log(m - 1) - torch.logsumexp(-nll, dim=-1)).mean()


class SufficientStatisticsLoss(_PolyViewLoss):
    """Sufficient-statistics poly-view contrastive loss :cite:`shidani2024polyview`.

    Each of a sample's ``M`` views is contrasted against the normalized mean of
    that sample's other ``M - 1`` views (Eq. 22 and 24, Algorithm 2). The
    leave-one-out means of every other sample are the negatives. The sample's
    other leave-one-out means are masked.

    Reduces to :class:`NTXEntLoss` when ``M == 2``. Under DDP the negatives span
    all ranks, using the same rank-offset scheme as :class:`NTXEntLoss`.

    Args:
        temperature (float, optional): The temperature scaling factor.
            Default is 0.5.
    """

    def __init__(self, temperature: float = 0.5):
        super().__init__(temperature=temperature)

    def forward(self, views: Sequence[torch.Tensor]) -> torch.Tensor:
        """Compute the sufficient-statistics contrastive loss.

        Args:
            views (Sequence[torch.Tensor]): ``M >= 2`` projections, each of
                shape ``[K, D]``. Row ``i`` of every tensor must come from the
                same sample.

        Returns:
            torch.Tensor: Scalar loss.
        """
        z = self._stack_views(views)  # [M, K, D]
        m, k = z.shape[:2]
        n = m * k
        # _compute re-normalizes the mean, as in the paper's Algorithm 2.
        rest = (z.sum(dim=0, keepdim=True) - z) / (m - 1)
        anchors = z.reshape(n, -1)
        candidates = torch.cat(all_gather(rest.reshape(n, -1)), dim=0)

        offset = get_rank() * n
        rows = torch.arange(n, device=z.device)
        targets = offset + rows
        mask = self._same_sample_mask(n, k, candidates.size(0), offset, z.device)
        mask[rows, targets] = False
        return self._compute(anchors, candidates, targets, mask=mask)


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


def _kl_divergence(
    p: torch.Tensor, log_p: torch.Tensor, log_q: torch.Tensor
) -> torch.Tensor:
    """Batch-mean ``KL(p || q)`` from probabilities ``p`` and both log-probabilities."""
    return (p * (log_p - log_q)).sum(dim=-1).mean()


def _mean_entropy(p: torch.Tensor, log_p: torch.Tensor) -> torch.Tensor:
    """Batch-mean Shannon entropy of the per-sample distributions ``p``."""
    return -(p * log_p).sum(dim=-1).mean()


def _entropy_of_global_mean(p: torch.Tensor) -> torch.Tensor:
    """Shannon entropy of the class distribution averaged over the global batch."""
    # Per-rank means are summed with the autograd-aware all_reduce and divided
    # by the world size, so under DDP the gradient is the exact gradient of
    # the entropy of the *global* mean distribution (paper Eq. 1 over the
    # global batch); the value matches the reference implementation's. In a
    # single process all_reduce is a no-op.
    mean = all_reduce(p.mean(dim=0)) / get_world_size()
    # A class whose mean probability underflowed to exactly 0 contributes
    # 0 * log(0) = 0 to the entropy, but the derivative of ``x * log(x)`` at 0
    # is -inf, and -inf times the (zero) gradient of such a probability is
    # NaN. Flooring the argument of the log at ``finfo.tiny`` (the smallest
    # positive normal float, about 1e-38 in float32) only affects
    # probabilities below that value, where it changes the entropy by a
    # negligible amount, and makes the derivative finite there, so the chain
    # rule yields the correct 0.
    tiny = torch.finfo(mean.dtype).tiny
    return -(mean * torch.log(mean.clamp_min(tiny))).sum()


class TWISTLoss(torch.nn.Module):
    """SSL objective used in TWIST :cite:`wang2021self`.

    Both views of an image are classified into ``C`` latent classes by a shared
    head that ends with a batch normalisation (no affine parameters) and a
    softmax. Given the two class-distribution matrices ``P1, P2`` of shape
    ``[B, C]``, the loss is::

        consistency + sharpness_weight * sharpness - diversity_weight * diversity

    where ``H`` is the Shannon entropy and ``KL`` the Kullback-Leibler divergence:

    - **consistency**: ``mean_i [KL(P1_i || P2_i) + KL(P2_i || P1_i)] / 2``.
      The two views of an image must receive the same class distribution.
    - **sharpness**: ``[mean_i H(P1_i) + mean_i H(P2_i)] / 2``. Each sample's
      distribution should be confident (minimised).
    - **diversity**: ``[H(mean_i P1_i) + H(mean_i P2_i)] / 2``. The batch-mean
      distribution should be close to uniform so every class is used (maximised).

    ``sharpness - diversity`` is a Monte-Carlo estimate of ``-I(X; Y)``, the
    negative mutual information between an image and its predicted class, so
    the objective cannot collapse to a constant prediction without any
    stop-gradient, momentum encoder, or negative pairs (paper, Sec. 3.2).

    Args:
        sharpness_weight (float, optional): Weight ``alpha`` of the sharpness
            term. Default is 1.0 (the paper's ResNet setting; 0.4 for ViTs).
        diversity_weight (float, optional): Weight ``beta`` of the diversity
            term. Default is 1.0.

    Note:
        - Inputs are *logits* (pre-softmax). The paper applies a batch
          normalisation without affine parameters right before the softmax
          ("NBS", Sec. 3.3); that layer belongs to the projection head, not to
          this loss.
        - Under DDP the diversity term uses the mean distribution of the
          **global** batch (all ranks), as in the reference implementation. In
          a single process the collective is a no-op. The consistency and
          sharpness terms are averages over the local batch.
        - The loss takes logits, so the statistics of the batch normalisation
          before the softmax are those of the head that produced them: per
          process (per GPU) under DDP for ``BatchNorm1d``, global for
          ``SyncBatchNorm`` (``sync_batchnorm=True`` on the Trainer).
        - Terms are computed in float32 (or the input precision if higher) and
          without an additive epsilon on the probabilities: ``log_softmax``
          handles vanishing probabilities exactly, and the only guard is a
          floor at ``torch.finfo(dtype).tiny`` (the smallest positive normal
          float) inside the ``log`` of the diversity term, which keeps its
          gradient finite when a class receives no mass at all.
        - The official code also has a sharpening temperature on the two
          entropy terms; it is 1 (a no-op) in every released recipe and is
          therefore not exposed.
    """

    def __init__(self, sharpness_weight: float = 1.0, diversity_weight: float = 1.0):
        super().__init__()
        self.sharpness_weight = sharpness_weight
        self.diversity_weight = diversity_weight

    def forward(self, z_i: torch.Tensor, z_j: torch.Tensor) -> torch.Tensor:
        """Compute the TWIST loss.

        Args:
            z_i (torch.Tensor): Class logits of the first view, shape ``[B, C]``.
            z_j (torch.Tensor): Class logits of the second view, shape ``[B, C]``.

        Returns:
            torch.Tensor: Scalar loss. It is bounded below by
            ``-diversity_weight * log(C)`` and is usually negative once the
            predictions are confident and balanced.
        """
        return self.terms(z_i, z_j)["loss"]

    def terms(self, z_i: torch.Tensor, z_j: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute the loss together with its three unweighted terms.

        Useful for logging and ablations; ``forward`` returns ``terms(...)["loss"]``.

        Args:
            z_i (torch.Tensor): Class logits of the first view, shape ``[B, C]``.
            z_j (torch.Tensor): Class logits of the second view, shape ``[B, C]``.

        Returns:
            dict[str, torch.Tensor]: Scalars ``"consistency"``, ``"sharpness"``
            and ``"diversity"`` (unweighted) plus the weighted ``"loss"``.
        """
        # At least float32: half inputs are promoted, float64 inputs stay exact.
        dtype = torch.promote_types(
            torch.promote_types(z_i.dtype, z_j.dtype), torch.float32
        )
        log_p_i = F.log_softmax(z_i.to(dtype), dim=-1)
        log_p_j = F.log_softmax(z_j.to(dtype), dim=-1)
        p_i, p_j = log_p_i.exp(), log_p_j.exp()

        consistency = 0.5 * (
            _kl_divergence(p_i, log_p_i, log_p_j)
            + _kl_divergence(p_j, log_p_j, log_p_i)
        )
        sharpness = 0.5 * (_mean_entropy(p_i, log_p_i) + _mean_entropy(p_j, log_p_j))
        diversity = 0.5 * (_entropy_of_global_mean(p_i) + _entropy_of_global_mean(p_j))
        loss = (
            consistency
            + self.sharpness_weight * sharpness
            - self.diversity_weight * diversity
        )
        return {
            "consistency": consistency,
            "sharpness": sharpness,
            "diversity": diversity,
            "loss": loss,
        }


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

            # Draw on the generator's device: it is a CPU generator on Neuron,
            # which rejects explicit device generators.
            rng_device = samples.device if generator is None else generator.device
            gauss = torch.randn(
                samples.size(1),
                self.slice_dim,
                device=rng_device,
                generator=generator,
            ).to(samples.device)
            q, _ = torch.linalg.qr(gauss)
            p = samples @ q
            n, d = p.shape
            mu = p.mean(0)
            centered = (p - mu) / (n - 1) ** 0.5
            ridge = self.eps**0.5 * torch.eye(d, device=p.device)
            # R^T R = Σ + εI, without forming the covariance.
            r = torch.linalg.qr(torch.cat([centered, ridge])).R
            logdet = 2 * r.diagonal().abs().log().sum()
            trace = centered.square().sum() + self.eps * d
            return 0.5 * (mu.square().sum() + trace - logdet - d) / d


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


class DCLLoss(torch.nn.Module):
    """Symmetric contrastive loss with positives excluded from the denominator.

    Introduced by Yeh et al., "Decoupled Contrastive Learning" (ECCV 2022)
    :cite:`yeh2022decoupled`. https://arxiv.org/abs/2110.06848

    Negatives span all distributed ranks using an autograd-aware gather.
    Each rank must supply the same number of samples. The loss averages over
    both views of the local batch and can be negative.

    Args:
        temperature: Positive, finite temperature scaling the cosine similarities.
    """

    def __init__(self, temperature: float = 0.1) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(self, z_i: torch.Tensor, z_j: torch.Tensor) -> torch.Tensor:
        """Compute the mean DCL loss for two aligned batches of projections.

        Args:
            z_i: First-view projections of shape [N, D].
            z_j: Second-view projections of shape [N, D].

        Returns:
            Scalar loss with gradients through both views and global candidates.

        Raises:
            ValueError: If projections do not share a nonempty [N, D] shape,
                or the global batch contains no negative samples.
        """
        if z_i.ndim != 2 or z_i.shape != z_j.shape or 0 in z_i.shape:
            raise ValueError("DCL projections must have the same nonempty [N, D] shape")

        anchors = F.normalize(torch.cat([z_i, z_j], dim=0), dim=-1)
        candidates = torch.cat(all_gather(anchors), dim=0)

        if candidates.size(0) <= 2:
            raise ValueError("DCL requires at least one negative sample per anchor")

        two_n = anchors.size(0)
        offset = get_rank() * two_n
        indices = torch.arange(two_n, device=anchors.device)
        positives = offset + (indices + z_i.size(0)) % two_n
        logits = anchors @ candidates.T / self.temperature
        positive_logits = logits[indices, positives]

        mask = torch.zeros_like(logits, dtype=torch.bool)
        mask[indices, offset + indices] = True
        mask[indices, positives] = True
        negative_logits = logits.masked_fill(mask, -torch.inf)

        return (torch.logsumexp(negative_logits, dim=1) - positive_logits).mean()
