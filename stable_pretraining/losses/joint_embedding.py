"""Joint embedding SSL losses.

This module contains joint embedding methods that learn to embed different views
of the same image close together in representation space. Includes both contrastive
(NTXentLoss) and non-contrastive (BYOL, VICReg, Barlow Twins, CPLearn, SACReg, TWIST) methods.
"""

from importlib.util import find_spec
from typing import Optional

import torch
import torch.nn.functional as F
from ..utils import all_gather, all_reduce, get_rank, get_world_size
from ..utils.distributed import rank_zero_warn
from .utils import VCRegLoss, check_paired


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
        check_paired(online_pred, target_proj)
        online_pred = F.normalize(online_pred, dim=-1, p=2)
        target_proj = F.normalize(target_proj, dim=-1, p=2)
        loss = 2 - 2 * (online_pred * target_proj).sum(dim=-1)
        return loss.mean()


_HAS_TRITON = torch.version.cuda is not None and find_spec("triton") is not None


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
        fused (bool, optional): Use first-order Triton regularization for supported
            CUDA projections. Defaults to False. See the VICReg method guide.
    """

    def __init__(
        self,
        sim_coeff: float = 25,
        std_coeff: float = 25,
        cov_coeff: float = 1,
        epsilon: float = 1e-4,
        fused: bool = False,
    ):
        super().__init__()
        self.sim_coeff = sim_coeff
        self.vcreg_loss = VCRegLoss(std_coeff, cov_coeff, epsilon)
        self.fused = fused
        self._warned_fallback = False

    def _fallback_reason(self, x, y) -> Optional[str]:
        """Return why the fused path cannot run, or ``None`` if it can."""
        # Constant strings only: formatting tensor metadata can break torch.compile.
        if not (x.is_cuda and x.device == y.device):
            return "the projections are not on the same CUDA device"
        if not _HAS_TRITON:
            return "Triton is not installed"
        if torch.cuda.get_device_capability(x.device)[0] < 8:
            return "the GPU is older than NVIDIA Ampere"
        if torch.backends.cuda.matmul.allow_tf32:
            return (
                "TF32 matmul is enabled, for example by "
                'torch.set_float32_matmul_precision("high")'
            )
        if x.ndim != 2 or x.shape != y.shape:
            return "the projections are not two matrices of the same shape"
        if x.dtype != y.dtype or x.dtype not in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
        ):
            return "the projections are not both FP32, FP16 or BF16"
        if x.shape[0] * get_world_size() not in (256, 512):
            return "the global batch size is not 256 or 512"
        if x.shape[1] not in (2048, 4096, 8192):
            return "the projection width is not 2048, 4096 or 8192"
        return None

    def _can_fuse(self, x, y) -> bool:
        return self._fallback_reason(x, y) is None

    def forward(self, z_i, z_j):
        """Compute the loss of the VICReg model.

        Args:
            z_i (torch.Tensor): Latent representation of the first augmented view of the batch.
            z_j (torch.Tensor): Latent representation of the second augmented view of the batch.

        Returns:
            float: The computed loss.
        """
        check_paired(z_i, z_j)
        repr_loss = F.mse_loss(z_i, z_j)

        if self.fused:
            reason = self._fallback_reason(z_i, z_j)
            if reason is None:
                from ._vicreg_triton import _FusedVCReg

                # Keep similarity local, exactly as in the unfused objective.
                x, y = z_i.contiguous(), z_j.contiguous()
                if get_world_size() > 1:
                    x = torch.cat(all_gather(x), dim=0)
                    y = torch.cat(all_gather(y), dim=0)
                reg = self.vcreg_loss
                penalty = _FusedVCReg.apply(
                    x, y, reg.std_coeff, reg.cov_coeff, reg.epsilon
                )
                return self.sim_coeff * repr_loss + penalty
            # Python warnings break fullgraph compilation on unsupported shapes.
            if not torch.compiler.is_compiling() and not self._warned_fallback:
                rank_zero_warn(
                    f"Fused VICReg is unavailable: {reason}. Falling back to PyTorch."
                )
                self._warned_fallback = True

        loss = self.sim_coeff * repr_loss + self.vcreg_loss(z_i) + self.vcreg_loss(z_j)
        return loss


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
        check_paired(z_i, z_j)
        if z_i.size(0) < 2:
            raise ValueError("Barlow Twins needs at least two samples")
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

        diag = torch.diagonal(c)
        on_diag = (diag - 1).square().sum()
        off_diag = c.square().sum() - diag.square().sum()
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
        check_paired(proj1, proj2)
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
        Q = scores.float()
        if Q.numel() == 0:
            return Q.clone() if Q is scores else Q
        max_val = Q.max()
        if Q is scores:
            Q = Q.sub(max_val)
        else:
            Q.sub_(max_val)
        Q.div_(self.epsilon).exp_()
        B, K = Q.shape
        if self.sinkhorn_iterations == 0:
            Q.div_(Q.sum(dim=1, keepdim=True))
            return Q
        u = torch.ones(B, device=Q.device, dtype=Q.dtype)
        with torch.autocast(device_type=Q.device.type, enabled=False):
            for _ in range(self.sinkhorn_iterations):
                v = (u @ Q).mul_(K).reciprocal_()
                u = (Q @ v).mul_(B).reciprocal_()
        Q.mul_(u.mul_(B).unsqueeze(1))
        Q.mul_(v.unsqueeze(0))
        return Q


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
    check_paired(z_i, z_j)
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
    own_idx = offset + local_idx
    self_mask = own_idx[:, None] == torch.arange(candidates.size(0), device=device)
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


# Names that moved into method folders stay importable from here.
from stable_pretraining._compat import moved_names_getattr as _moved_names_getattr  # noqa: E402

__getattr__ = _moved_names_getattr(__name__)
