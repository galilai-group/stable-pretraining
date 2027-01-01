"""Multimodal SSL losses.

This module contains losses for multimodal self-supervised learning,
particularly for image-text contrastive learning like CLIP.
"""

import math

import torch
from typing import Optional

from ..utils import all_gather, get_rank
from .joint_embedding import InfoNCELoss
from .utils import check_paired, off_diagonal


class CLIPLoss(InfoNCELoss):
    """CLIP loss (symmetric bidirectional InfoNCE).

    As used in CLIP :cite:`radford2021learning`.
    Computes symmetric cross-entropy over image-text and text-image logits.

    Args:
        temperature (float, optional): Softmax temperature. Default is 0.07.
            (If you use a learnable logit_scale in your model, pass it to
            forward(...) and this temperature will be ignored.)
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__(temperature=temperature)

    def forward(
        self,
        feats_i: torch.Tensor,
        feats_j: torch.Tensor,
        logit_scale: Optional[torch.Tensor | float] = None,
    ) -> torch.Tensor:
        # Under DDP, each local anchor is scored against the candidates gathered
        # from all ranks; the positive (its paired feature) sits at the diagonal
        # offset into this rank's block of the global candidate set. In a single
        # process this is just the diagonal (rank 0, gather is a no-op).
        check_paired(feats_i, feats_j)
        batch = feats_i.size(0)
        offset = get_rank() * batch
        targets = offset + torch.arange(batch, device=feats_i.device)

        candidates_j = torch.cat(all_gather(feats_j), dim=0)
        candidates_i = torch.cat(all_gather(feats_i), dim=0)

        # calculate loss in both directions
        loss_i = self._compute(
            anchors=feats_i,
            candidates=candidates_j,
            targets=targets,
            logit_scale=logit_scale,
        )
        loss_j = self._compute(
            anchors=feats_j,
            candidates=candidates_i,
            targets=targets,
            logit_scale=logit_scale,
        )

        return 0.5 * (loss_i + loss_j)


class SigLIPLoss(torch.nn.Module):
    """Sigmoid loss for language-image pre-training (SigLIP).

    As used in SigLIP :cite:`zhai2023sigmoid`. Every image-text pair is an
    independent binary classification: positives (matching pairs, aligned on
    the batch diagonal) get label ``+1`` and all other pairs get ``-1``. The
    loss is ``-sum(log sigmoid(label * logit)) / batch_size`` with
    ``logit = exp(logit_scale) * <img, txt> + logit_bias``.

    Under DDP, each rank scores its local images against the text features
    gathered from all ranks. Because the loss is a sum over independent pairs,
    the mean of the per-rank losses equals the single-process loss on the
    global batch, and each pair is computed exactly once across ranks.

    Args:
        init_logit_scale: Initial value of the learnable log-space scale. The
            effective multiplier is ``exp(logit_scale)``. Defaults to
            ``log(10)`` (paper default).
        init_logit_bias: Initial value of the learnable logit bias. Defaults to
            ``-10`` (paper default), which keeps the initial loss from being
            dominated by the many negatives.
        normalize: L2-normalize image and text features before computing
            logits. Defaults to ``True``.
        gather_distributed: Gather text features across ranks so every image
            sees negatives from the global batch. Defaults to ``True``.

    Note:
        With ``gather_distributed=True`` under DDP, every rank must pass the
        same batch size, because the text features are gathered with
        ``all_gather``.
    """

    def __init__(
        self,
        init_logit_scale: float = math.log(10.0),
        init_logit_bias: float = -10.0,
        normalize: bool = True,
        gather_distributed: bool = True,
    ):
        super().__init__()
        self.logit_scale = torch.nn.Parameter(torch.tensor(float(init_logit_scale)))
        self.logit_bias = torch.nn.Parameter(torch.tensor(float(init_logit_bias)))
        self.normalize = normalize
        self.gather_distributed = gather_distributed

    def forward(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the SigLIP loss.

        Args:
            image_features: Image embeddings ``[B, D]``.
            text_features: Text embeddings ``[B, D]``, paired row-wise with
                ``image_features``.

        Returns:
            Scalar loss: summed pairwise sigmoid loss divided by the local
            batch size.
        """
        if image_features.shape[0] != text_features.shape[0]:
            raise ValueError(
                "SigLIPLoss expects paired image/text batches with the same batch size."
            )

        if self.normalize:
            image_features = torch.nn.functional.normalize(image_features, dim=-1)
            text_features = torch.nn.functional.normalize(text_features, dim=-1)

        batch = image_features.size(0)
        if self.gather_distributed:
            # The positive for local image i sits at this rank's offset into
            # the gathered text block. Without a process group the gather
            # returns only the local features, so the offset is 0.
            gathered = all_gather(text_features)
            candidates = torch.cat(gathered, dim=0)
            offset = get_rank() * batch if len(gathered) > 1 else 0
        else:
            candidates = text_features
            offset = 0

        logits = (
            self.logit_scale.exp() * (image_features @ candidates.T) + self.logit_bias
        )

        labels = -torch.ones_like(logits)
        rows = torch.arange(batch, device=logits.device)
        labels[rows, offset + rows] = 1.0

        return -torch.nn.functional.logsigmoid(labels * logits).sum() / batch


class LossyMultimodalJEPALoss(torch.nn.Module):
    """Intersection-complement multimodal JEPA objective for asymmetric sensors.

    Symmetric cross-modal alignment collapses modality-specific factors that
    only one sensor observes :cite:`balestriero2026platonic`, while linear
    zero-covariance splits leak curved shared transformations such as ``cos(q)``
    and ``q^2 - 1`` into private channels :cite:`boissiere2027lossymultimodal`.

    Each view has shape ``[B, shared_dim + priv_dim]``. The first ``shared_dim``
    coordinates fuse across alive sensors with optional radial Huber clipping.
    The remaining private coordinates subtract a closed-form ridge projection
    onto a bounded quadratic and trigonometric basis of detached shared
    coordinates, optionally fitted on a calibration mask so boundary-coupled
    signals survive. All moments scale as ``O(1)`` in width ``D``, fuse into a
    single distributed ``all_gather``, and perform zero host synchronizations
    on CUDA and CPU (falling back to CPU ``float64`` linear solves only on
    Apple MPS).

    Args:
        shared_dim: Number of leading shared coordinates in both modalities.
        ridge_lambda: L2 ridge penalty per effective sample for basis projection.
        align_coeff: Weight of paired shared-subspace MSE on jointly alive rows.
        orth_coeff: Weight of residual basis-to-private cross-covariance penalty.
        std_coeff: Variance hinge weight on shared and private subspaces.
        cov_coeff: Off-diagonal covariance weight (scaled by ``1 / D``).
        huber_clip: Optional radial Huber multiplier for alive-frame outlier
            clipping in :meth:`fuse_step` (``None`` disables clipping).
        epsilon: Numerical floor for standard deviation.
        gather_distributed: Gather features across DDP ranks in one collective.
    """

    def __init__(
        self,
        shared_dim: int,
        ridge_lambda: float = 0.05,
        align_coeff: float = 10.0,
        orth_coeff: float = 4.0,
        std_coeff: float = 25.0,
        cov_coeff: float = 1.0,
        huber_clip: Optional[float] = None,
        epsilon: float = 1e-4,
        gather_distributed: bool = True,
    ) -> None:
        super().__init__()
        if shared_dim < 1:
            raise ValueError("shared_dim must be at least 1.")
        if not math.isfinite(ridge_lambda) or ridge_lambda <= 0.0:
            raise ValueError("ridge_lambda must be finite and positive.")
        if not math.isfinite(epsilon) or epsilon <= 0.0:
            raise ValueError("epsilon must be finite and positive.")
        if any(
            not math.isfinite(c) or c < 0.0
            for c in (align_coeff, orth_coeff, std_coeff, cov_coeff)
        ):
            raise ValueError("loss coefficients must be finite and nonnegative.")
        if huber_clip is not None and (
            not math.isfinite(huber_clip) or huber_clip <= 0.0
        ):
            raise ValueError("huber_clip must be finite and positive when set.")

        self.shared_dim = int(shared_dim)
        self.ridge_lambda = float(ridge_lambda)
        self.align_coeff = float(align_coeff)
        self.orth_coeff = float(orth_coeff)
        self.std_coeff = float(std_coeff)
        self.cov_coeff = float(cov_coeff)
        self.huber_clip = None if huber_clip is None else float(huber_clip)
        self.epsilon = float(epsilon)
        self.gather_distributed = bool(gather_distributed)
        self.register_buffer("_innov_scale", torch.ones((), dtype=torch.float32))
        m = min(self.shared_dim, 8)
        ii, jj = torch.triu_indices(m, m, offset=1)
        self.register_buffer("_pair_i", ii, persistent=False)
        self.register_buffer("_pair_j", jj, persistent=False)

    def _bounded_basis(self, z_shared: torch.Tensor) -> torch.Tensor:
        zb = 3.0 * torch.tanh(z_shared / 3.0)
        hp = 0.5 * math.pi
        ones = torch.ones((zb.size(0), 1), device=zb.device, dtype=zb.dtype)
        pairs = zb[:, self._pair_i] * zb[:, self._pair_j]
        return torch.cat(
            (
                ones,
                zb,
                zb.square() - 1.0,
                pairs,
                torch.cos(hp * zb),
                torch.sin(hp * zb),
            ),
            dim=-1,
        )

    def _residualize_and_orth(
        self,
        phi: torch.Tensor,
        raw_priv: torch.Tensor,
        gate: torch.Tensor,
        calib_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        w_cal = gate * calib_mask
        use_cal = (w_cal.sum() >= 2.0).to(dtype=torch.float32)
        w_fit = use_cal * w_cal + (1.0 - use_cal) * gate

        sdev = torch.device("cpu") if phi.device.type == "mps" else phi.device
        sw = w_fit.sqrt().to(device=sdev, dtype=torch.float64)
        xw, yw = (
            phi.to(device=sdev, dtype=torch.float64) * sw,
            raw_priv.to(device=sdev, dtype=torch.float64) * sw,
        )
        n_eff = w_fit.sum().to(device=sdev, dtype=torch.float64).clamp_min(1.0)
        reg = torch.eye(xw.size(1), device=sdev, dtype=torch.float64) * (
            self.ridge_lambda * n_eff
        )
        reg[0, 0] = 1e-8
        w_star = torch.linalg.solve(xw.T @ xw + reg, xw.T @ yw).to(
            device=phi.device, dtype=torch.float32
        )
        z_priv = gate * (raw_priv - phi @ w_star)

        nf = w_fit.sum().clamp_min(1.0)
        fc = w_fit * (phi[:, 1:] - (w_fit * phi[:, 1:]).sum(dim=0, keepdim=True) / nf)
        fn = fc / ((fc.square().sum(dim=0, keepdim=True) / nf) + self.epsilon).sqrt()
        zc = w_fit * (z_priv - (w_fit * z_priv).sum(dim=0, keepdim=True) / nf)
        orth_loss = ((fn.T @ zc) / nf).square().sum() / z_priv.size(1)
        return z_priv, orth_loss

    def _weighted_vcreg(self, z: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        n_eff = gate.sum().clamp_min(2.0)
        zc = gate.sqrt() * (z - (gate * z).sum(dim=0, keepdim=True) / n_eff)
        denom = (n_eff - 1.0).clamp_min(1.0)
        std_loss = (
            torch.nn.functional.relu(
                1.0 - (zc.square().sum(dim=0) / denom + self.epsilon).sqrt()
            ).mean()
            * 0.5
        )
        cov_loss = off_diagonal((zc.T @ zc) / denom).square().sum() / z.size(1)
        return self.std_coeff * std_loss + self.cov_coeff * cov_loss

    def fuse_step(
        self,
        sh_a: torch.Tensor,
        sh_b: torch.Tensor,
        gate_a: torch.Tensor,
        gate_b: torch.Tensor,
    ) -> torch.Tensor:
        """Precision-fuse shared coordinates with optional radial Huber outlier clipping.

        Note: :meth:`forward` passes globally gathered tensors here under DDP so
        ``_innov_scale`` updates identically across ranks.
        """
        ga = gate_a.reshape(-1, 1).float().clamp(0.0, 1.0)
        gb = gate_b.reshape(-1, 1).float().clamp(0.0, 1.0)
        if self.huber_clip is not None:
            both = (ga > 0.0) & (gb > 0.0)
            bf = both.to(torch.float32)
            rad = torch.linalg.vector_norm(
                sh_a.float() - sh_b.float(), dim=-1, keepdim=True
            )
            if self.training:
                with torch.no_grad():
                    cnt = bf.sum()
                    upd = (cnt > 0.0).to(torch.float32)
                    new_s = 0.95 * self._innov_scale + 0.05 * (
                        (rad.detach() * bf).sum() / cnt.clamp_min(1.0)
                    ).clamp_min(1e-3)
                    self._innov_scale.copy_(
                        upd * new_s + (1.0 - upd) * self._innov_scale
                    )
            th = self.huber_clip * self._innov_scale.clamp_min(1e-3)
            ga = torch.where(
                both,
                ga
                * torch.where(rad > th, th / rad.clamp_min(1e-6), torch.ones_like(rad)),
                ga,
            )
        g_sum = ga + gb
        return torch.where(
            g_sum > 0.0,
            (ga * sh_a.float() + gb * sh_b.float()) / g_sum.clamp_min(1e-6),
            torch.zeros_like(sh_a, dtype=torch.float32),
        )

    def forward(
        self,
        z_a: torch.Tensor,
        z_b: torch.Tensor,
        gate_a: Optional[torch.Tensor] = None,
        gate_b: Optional[torch.Tensor] = None,
        calib_mask_a: Optional[torch.Tensor] = None,
        calib_mask_b: Optional[torch.Tensor] = None,
        return_latents: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if z_a.ndim != 2 or z_b.ndim != 2 or z_a.size(0) != z_b.size(0):
            raise ValueError(
                f"Expected paired 2D views with equal batch size, got {tuple(z_a.shape)} and {tuple(z_b.shape)}."
            )
        da, db, s = z_a.size(1), z_b.size(1), self.shared_dim
        if da <= s or db <= s:
            raise ValueError(f"View widths {da} and {db} must exceed shared_dim={s}.")

        b, dev = z_a.size(0), z_a.device
        with torch.autocast(device_type=dev.type, enabled=False):
            ones = torch.ones((b, 1), device=dev, dtype=torch.float32)
            ga0 = (
                ones
                if gate_a is None
                else gate_a.reshape(b, 1).to(dev, torch.float32).clamp(0.0, 1.0)
            )
            gb0 = (
                ones
                if gate_b is None
                else gate_b.reshape(b, 1).to(dev, torch.float32).clamp(0.0, 1.0)
            )
            cma = (
                ones
                if calib_mask_a is None
                else calib_mask_a.reshape(b, 1).to(dev, torch.float32).clamp(0.0, 1.0)
            )
            cmb = (
                ones
                if calib_mask_b is None
                else calib_mask_b.reshape(b, 1).to(dev, torch.float32).clamp(0.0, 1.0)
            )

            va = (ga0 > 0.0) & torch.isfinite(z_a).all(dim=-1, keepdim=True)
            vb = (gb0 > 0.0) & torch.isfinite(z_b).all(dim=-1, keepdim=True)
            ga, gb = (
                torch.where(va, ga0, torch.zeros_like(ga0)),
                torch.where(vb, gb0, torch.zeros_like(gb0)),
            )
            za = torch.where(
                va, z_a.float(), torch.zeros((b, da), device=dev, dtype=torch.float32)
            )
            zb = torch.where(
                vb,
                z_b.to(dev, torch.float32),
                torch.zeros((b, db), device=dev, dtype=torch.float32),
            )

            packed = torch.cat((za, zb, ga, gb, cma, cmb), dim=-1)
            gathered = all_gather(packed) if self.gather_distributed else [packed]
            packed_g = torch.cat(gathered, dim=0)
            if packed_g.size(0) < 2:
                raise ValueError(
                    "LossyMultimodalJEPALoss requires at least two samples."
                )

            za_g, zb_g, ga_g, gb_g, cma_g, cmb_g = torch.split(
                packed_g, [da, db, 1, 1, 1, 1], dim=-1
            )
            sh_a, raw_pa, sh_b, raw_pb = (
                za_g[:, :s],
                za_g[:, s:],
                zb_g[:, :s],
                zb_g[:, s:],
            )
            z_sh = self.fuse_step(sh_a, sh_b, ga_g, gb_g)
            w_pair = ga_g * gb_g
            align_loss = (w_pair * (sh_a - sh_b).square()).sum() / (
                w_pair.sum() * s
            ).clamp_min(1.0)

            phi = self._bounded_basis(z_sh.detach())
            z_pa, orth_a = self._residualize_and_orth(phi, raw_pa, ga_g, cma_g)
            z_pb, orth_b = self._residualize_and_orth(phi, raw_pb, gb_g, cmb_g)
            reg_loss = (
                self._weighted_vcreg(z_sh, torch.maximum(ga_g, gb_g))
                + self._weighted_vcreg(z_pa, ga_g)
                + self._weighted_vcreg(z_pb, gb_g)
            )
            loss = (
                self.align_coeff * align_loss
                + reg_loss
                + self.orth_coeff * (orth_a + orth_b)
            )

        if return_latents:
            off = get_rank() * b if len(gathered) > 1 else 0
            return loss, z_sh[off : off + b], z_pa[off : off + b], z_pb[off : off + b]
        return loss
