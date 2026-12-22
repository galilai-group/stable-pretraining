"""Action-conditioned Controllability-Gramian regularization for world models.

Replaces isotropic latent covariance penalties (such as ``VCRegLoss`` and
``SlicedEppsPulley`` / ``SIGReg``) on action-conditioned transitions
``(z_t, action_t, z_{t+1})``. Isotropic covariance targets assign equal unit
variance to uncontrollable background clutter (``ker W_H``) and exponentially
attenuate unstable physical modes relative to their multi-step finite-horizon
controllability Gramian ``W_H = sum_{k=0}^{H-1} A^k B B^T (A^T)^k``.

``ControllabilityGramRegLoss`` estimates ``O(D)``-invariant precision-studentized
local linear dynamics in guarded ``float64`` (with CUDA TF32 disabled),
separates the actuated subspace ``U_ctrl`` from ``ker W_H`` using the
Marchenko-Pastur SNR edge, shapes controllable variance via a log-tempered
Gramian spectrum, and quenches orthogonal uncontrollable distractor variance.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ..utils import all_gather


@contextmanager
def _no_tf32_float64_context() -> Iterator[None]:
    """Temporarily disable CUDA TF32 matmul flags inside float64 spectral blocks."""
    has_cuda_matmul = hasattr(torch.backends, "cuda") and hasattr(
        torch.backends.cuda, "matmul"
    )
    has_cudnn = hasattr(torch.backends, "cudnn") and hasattr(
        torch.backends.cudnn, "allow_tf32"
    )
    prev_matmul = torch.backends.cuda.matmul.allow_tf32 if has_cuda_matmul else False
    prev_cudnn = torch.backends.cudnn.allow_tf32 if has_cudnn else False
    try:
        if has_cuda_matmul:
            torch.backends.cuda.matmul.allow_tf32 = False
        if has_cudnn:
            torch.backends.cudnn.allow_tf32 = False
        yield
    finally:
        if has_cuda_matmul:
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul
        if has_cudnn:
            torch.backends.cudnn.allow_tf32 = prev_cudnn


def _ledoit_wolf_covariance(
    embeddings: Tensor,
    min_shrinkage: float = 1.0e-3,
) -> tuple[Tensor, float]:
    """Compute analytical Ledoit-Wolf (2004) shrinkage covariance in float64 (safe when B <= D)."""
    n_samples, dim = embeddings.shape
    n_f = float(max(n_samples, 1))
    zc = embeddings - embeddings.mean(dim=0, keepdim=True)
    sample_cov = (zc.T @ zc) / float(max(n_samples - 1, 1))
    sample_cov = 0.5 * (sample_cov + sample_cov.T)

    # Exact Ledoit-Wolf (2004) shrinkage intensity delta* = clamp(b^2 / d^2, 0, 1) on S_n = (1/n) Z_c^T Z_c
    s_n = (zc.T @ zc) / n_f
    mu_n = torch.trace(s_n) / float(dim)
    eye_d = torch.eye(dim, device=embeddings.device, dtype=torch.float64)
    delta_n = s_n - eye_d * mu_n
    d2 = torch.sum(delta_n * delta_n) / float(dim)

    mu = torch.trace(sample_cov) / float(dim)
    target = eye_d * torch.clamp(mu, min=1.0e-6)

    if float(d2.detach().item()) <= 1.0e-16:
        shrinkage = 1.0
    else:
        z2 = zc * zc
        beta_num = (z2.T @ z2) / n_f - s_n.square()
        b2 = torch.sum(beta_num) / (n_f * float(dim))
        raw_delta = float((b2 / d2).detach().clamp(0.0, 1.0).item())
        rank_floor = max(min_shrinkage, 0.05 if n_samples <= dim else min_shrinkage)
        shrinkage = max(rank_floor, min(1.0, raw_delta))

    shrunk_cov = (1.0 - shrinkage) * sample_cov + shrinkage * target
    shrunk_cov = 0.5 * (shrunk_cov + shrunk_cov.T)
    return shrunk_cov, shrinkage


def _effective_rank(embeddings: Tensor) -> float:
    """Compute Roy-Vetterli spectral-entropy effective rank exp(H(p))."""
    with torch.no_grad(), _no_tf32_float64_context():
        z64 = embeddings.detach().to(dtype=torch.float64)
        if z64.shape[0] < 2:
            return 1.0
        zc = z64 - z64.mean(dim=0, keepdim=True)
        svals = torch.linalg.svdvals(zc)
        var = svals * svals
        total = torch.sum(var)
        if float(total.item()) <= 1.0e-15:
            return 1.0
        probs = torch.clamp(var / total, min=1.0e-15)
        entropy = -torch.sum(probs * torch.log(probs))
        return float(torch.exp(entropy).item())


def temporal_variance_fraction(z_seq: Tensor) -> float:
    """Compute intra-sequence temporal variance ratio ``E_B[Var_T(z)] / Var_{B,T}(z)``.

    Values near ``0.0`` flag slow-feature collapse where embeddings capture static
    scene identity while ignoring intra-episode state motion. Accepts either a 3D
    sequence ``[B, T, D]`` or a 2-step transition stack ``torch.stack([z_t, z_next], dim=1)``.
    """
    if z_seq.ndim == 2:
        z_seq = z_seq.unsqueeze(0)
    if z_seq.ndim != 3:
        raise ValueError(
            f"Expected 3D sequence [B, T, D] or 2D [T, D], got shape {tuple(z_seq.shape)}."
        )
    if z_seq.shape[1] < 2:
        return 0.0
    with torch.no_grad(), _no_tf32_float64_context():
        z64 = z_seq.detach().to(dtype=torch.float64)
        within_var = torch.mean(torch.var(z64, dim=1, unbiased=False))
        flat = z64.reshape(-1, z64.shape[-1])
        total_var = torch.mean(torch.var(flat, dim=0, unbiased=False))
        if float(total_var.item()) <= 1.0e-15:
            return 0.0
        return float((within_var / total_var).clamp(0.0, 1.0).item())


@torch.no_grad()
def infer_controllable_subspace(
    z_t: Tensor,
    action: Tensor,
    z_next: Tensor,
    *,
    horizon: int = 5,
    ridge: float = 1.0e-3,
    mp_safety: float = 3.2,
    quenched_var_floor: float = 1.0e-2,
    controllable_dim: Optional[int] = None,
    whiten_input: bool = True,
) -> tuple[Tensor, Tensor, dict[str, Any]]:
    """Estimate the ``O(D)``-invariant controllable subspace ``U_ctrl`` and SNR Gramian spectrum.

    Uses state-whitened ridge regression and residual-precision studentization
    ``W_SNR = M W_H M`` (where ``M = (Cov_resid + floor * I)^(-1/2)``) so high-variance
    uncontrollable background or Noisy-TV channels cannot dominate finite-sample ridge
    regression or masquerade as controllable directions.

    Returns:
        Tuple ``(u_ctrl, evals_ctrl, diagnostics)`` where ``u_ctrl`` has orthonormal
        columns ``[D, d_ctrl]`` in ambient latent coordinates and ``evals_ctrl`` gives
        the descending SNR Gramian eigenvalues ``[d_ctrl]``.
    """
    if z_t.ndim != 2 or z_next.ndim != 2 or action.ndim != 2:
        raise ValueError("z_t, action, and z_next must be 2D tensors [N, dim].")
    if z_t.shape != z_next.shape or z_t.shape[0] != action.shape[0]:
        raise ValueError(
            f"Shape mismatch across z_t={tuple(z_t.shape)}, action={tuple(action.shape)}, "
            f"z_next={tuple(z_next.shape)}."
        )
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}.")

    n_samples, d_amb = z_t.shape
    m_act = action.shape[1]
    if n_samples < 4:
        raise ValueError(f"Need at least 4 transition samples, got N={n_samples}.")

    with _no_tf32_float64_context():
        use_cpu = z_t.device.type == "mps"
        work_dev = torch.device("cpu") if use_cpu else z_t.device
        z0 = z_t.detach().to(device=work_dev, dtype=torch.float64)
        z1 = z_next.detach().to(device=work_dev, dtype=torch.float64)
        u0 = action.detach().to(device=work_dev, dtype=torch.float64)

        z_mean = 0.5 * (z0.mean(dim=0, keepdim=True) + z1.mean(dim=0, keepdim=True))
        z0c = z0 - z_mean
        z1c = z1 - z_mean
        u0c = u0 - u0.mean(dim=0, keepdim=True)
        u_var = float(u0c.square().mean().item())
        u_rms = torch.sqrt(torch.clamp(u0c.square().mean(), min=1.0e-8))
        u_std = u0c / u_rms

        if whiten_input:
            cov_z = (z0c.T @ z0c) / float(n_samples)
            ev_z, vc_z = torch.linalg.eigh(0.5 * (cov_z + cov_z.T))
            floor_z = max(
                float(quenched_var_floor),
                1.0e-6,
                1.0e-3 * float(ev_z.max().clamp(min=0.0).item()),
            )
            mz_inv_sqrt = (
                vc_z * torch.rsqrt(torch.clamp(ev_z, min=floor_z)).unsqueeze(0)
            ) @ vc_z.T
            mz_sqrt = (
                vc_z * torch.sqrt(torch.clamp(ev_z, min=floor_z)).unsqueeze(0)
            ) @ vc_z.T
        else:
            ev_z = torch.ones((d_amb,), device=work_dev, dtype=torch.float64)
            vc_z = torch.eye(d_amb, device=work_dev, dtype=torch.float64)
            mz_inv_sqrt = vc_z
            mz_sqrt = vc_z

        zw0 = z0c @ mz_inv_sqrt
        reg = torch.cat([zw0, u_std], dim=-1)
        gram = (reg.T @ reg) / float(n_samples) + float(ridge) * torch.eye(
            d_amb + m_act, device=work_dev, dtype=torch.float64
        )
        weights = torch.linalg.solve(gram, (reg.T @ z1c) / float(n_samples))
        a_hat = weights[:d_amb, :].T @ mz_inv_sqrt
        b_hat = weights[d_amb:, :].T

        # Conditional action excitation ratio (1 - R^2_{u|z}) measures policy collinearity VIF
        gram_zz = (zw0.T @ zw0) / float(n_samples) + float(ridge) * torch.eye(
            d_amb, device=work_dev, dtype=torch.float64
        )
        u_hat_from_z = zw0 @ torch.linalg.solve(
            gram_zz, (zw0.T @ u_std) / float(n_samples)
        )
        tot_u_var = float(u_std.square().mean().clamp(min=1.0e-12).item())
        cond_u_var = float((u_std - u_hat_from_z).square().mean().clamp(min=0.0).item())
        action_exc_ratio = float(min(1.0, max(0.0, cond_u_var / tot_u_var)))
        vif_action = 1.0 / max(action_exc_ratio, 0.05)

        pred = z0c @ a_hat.T + u_std @ b_hat.T
        resid = z1c - pred
        ss_res = torch.sum(resid * resid)
        ss_tot = torch.clamp(torch.sum(z1c * z1c), min=1.0e-12)
        dyn_r2 = float((1.0 - ss_res / ss_tot).clamp(-1.0, 1.0).item())

        cov_res = (resid.T @ resid) / float(n_samples)
        cov_z1 = (z1c.T @ z1c) / float(n_samples)
        ev_r, vc_r = torch.linalg.eigh(0.5 * (cov_res + cov_res.T))
        med_ev = float(torch.median(torch.clamp(ev_r, min=1.0e-8)).item())
        floor_ev = max(0.03**2, min(0.08**2, 0.05 * med_ev))
        m_prec_raw = (
            vc_r * torch.rsqrt(torch.clamp(ev_r, min=floor_ev)).unsqueeze(0)
        ) @ vc_r.T
        # Continuous O(D)-invariant Lyapunov dead-zone prevents already-quenched
        # null channels (ev_z << 1) from being re-amplified by 1/sqrt(floor_ev),
        # without suppressing unit-scale controllable modes under 20x clutter.
        dead_floor = float(quenched_var_floor)
        w_dead = torch.clamp(ev_z, min=0.0) / (torch.clamp(ev_z, min=0.0) + dead_floor)
        p_dead = (vc_z * torch.sqrt(w_dead).unsqueeze(0)) @ vc_z.T
        m_prec = 0.5 * (p_dead @ m_prec_raw @ p_dead + (p_dead @ m_prec_raw @ p_dead).T)

        # Guard whitened spectral norm of A_hat against transient warm-up bursts
        a_zw = mz_inv_sqrt @ a_hat @ mz_sqrt
        s_max = float(torch.linalg.svdvals(a_zw)[0].item())
        if s_max > 1.15:
            a_hat = a_hat * (1.15 / s_max)

        w_raw = torch.zeros((d_amb, d_amb), device=work_dev, dtype=torch.float64)
        cur = b_hat
        for _ in range(horizon):
            w_raw = w_raw + (cur @ cur.T)
            cur = a_hat @ cur
        w_snr = m_prec @ w_raw @ m_prec
        evals_asc, evecs_asc = torch.linalg.eigh(0.5 * (w_snr + w_snr.T))
        evals_desc = torch.flip(evals_asc.clamp(min=0.0), dims=[0])
        evecs_desc = torch.flip(evecs_asc, dims=[1])

        cand_dirs = m_prec @ evecs_desc
        cand_dirs = cand_dirs / torch.clamp(
            torch.linalg.norm(cand_dirs, dim=0, keepdim=True), min=1.0e-12
        )
        dof_scale = float(n_samples) / max(float(n_samples - d_amb - m_act), 8.0)
        res_var_dir = ((cand_dirs.T @ cov_res) * cand_dirs.T).sum(dim=-1) * dof_scale
        tot_var_dir = torch.clamp(
            ((cand_dirs.T @ cov_z1) * cand_dirs.T).sum(dim=-1), min=1.0e-12
        )
        r2_adj_dir = 1.0 - (res_var_dir / tot_var_dir)

        max_ctrl = min(d_amb, m_act * horizon)
        mp_base = ((1.0 + (float(d_amb) / max(float(n_samples), 16.0)) ** 0.5) ** 2) * (
            float(m_act) / max(float(n_samples), 16.0)
        )
        mp_thresh = float(mp_safety) * mp_base
        if u_var <= 1.0e-12:
            above_mp = 0
        else:
            above_mp = int((evals_desc[:max_ctrl] > mp_thresh).sum().item())
        d_inf = min(max_ctrl, above_mp)

        for k in range(1, d_inf):
            ev_prev = float(evals_desc[k - 1].item())
            ev_cur = float(evals_desc[k].item())
            ev_top = float(evals_desc[0].item())
            standard_cliff = (
                k >= m_act
                and ev_prev > 12.0 * mp_base
                and ev_cur < 9.5 * mp_base
                and ev_prev / max(ev_cur, 1.0e-8) > 5.0
                and float(r2_adj_dir[k].item()) < 0.75
            )
            persistent_null_cliff = (
                k >= m_act
                and ev_cur < 3.5 * float(horizon) * vif_action * mp_thresh
                and ev_cur < 0.005 * max(ev_top, 1.0e-8)
                and ev_prev / max(ev_cur, 1.0e-8) > 120.0
            )
            if standard_cliff or persistent_null_cliff:
                d_inf = k
                break

        d_use = (
            max(1, min(d_amb, int(controllable_dim)))
            if controllable_dim is not None
            else d_inf
        )
        if d_use > 0:
            u_amb, _ = torch.linalg.qr(m_prec @ evecs_desc[:, :d_use])
            evals_ctrl = evals_desc[:d_use]
            proj_ctrl = (z0c @ u_amb) @ u_amb.T
            z_null = z0c - proj_ctrl
            tot_var = float(z0c.square().sum().clamp(min=1.0e-12).item())
            null_var_ratio = float(
                (z_null.square().sum() / tot_var).clamp(0.0, 1.0).item()
            )
        else:
            u_amb = torch.zeros((d_amb, 0), device=work_dev, dtype=torch.float64)
            evals_ctrl = torch.zeros((0,), device=work_dev, dtype=torch.float64)
            null_var_ratio = 1.0

        diag = {
            "controllable_rank": int(d_inf),
            "active_controllable_dim": int(d_use),
            "ambient_dim": int(d_amb),
            "mp_threshold": float(mp_thresh),
            "dynamics_r2": dyn_r2,
            "action_excitation_ratio": 0.0 if u_var <= 1.0e-12 else action_exc_ratio,
            "nullspace_variance_ratio": null_var_ratio,
            "effective_rank": _effective_rank(z0),
            "temporal_variance_fraction": temporal_variance_fraction(
                torch.stack([z0, z1], dim=1)
            ),
            "top_snr_eigenvalue": 0.0
            if u_var <= 1.0e-12
            else float(evals_desc[0].item()),
        }

    out_dtype = z_t.dtype if z_t.dtype.is_floating_point else torch.float32
    return (
        u_amb.to(device=z_t.device, dtype=out_dtype),
        evals_ctrl.to(device=z_t.device, dtype=out_dtype),
        diag,
    )


class ControllabilityGramRegLoss(nn.Module):
    """Action-conditioned Controllability-Gramian covariance regularizer.

    Drop-in replacement for ``VCRegLoss`` or ``SlicedEppsPulley`` (``SIGReg``) in
    action-conditioned JEPA world models (e.g. ``LeWM``, ``stable-worldmodel``).
    Shapes the latent covariance toward a log-tempered controllable spectrum on
    ``U_ctrl = im(W_SNR)`` while quenching orthogonal distractor variance in
    ``ker(W_SNR)``.

    Args:
        horizon: Finite-horizon controllability rollout steps ``H >= 1``.
        temper_alpha: Logarithmic tempering strength ``alpha >= 0`` preserving
            multi-step / unstable control directions without ill-conditioning.
        nullspace_weight: Penalty weight on orthogonal uncontrollable variance
            ``||(z - mu)(I - U_ctrl U_ctrl^T)||_F^2 / (N * (D - d_ctrl))``.
        mp_safety: Marchenko-Pastur SNR threshold multiplier for automatic
            controllable rank discovery when ``controllable_dim=None``.
        controllable_dim: Optional fixed controllable rank ``1 <= d <= D``. When
            ``None`` (default), inferred automatically from the ``W_SNR`` spectrum.
        min_var_per_ctrl_dim: Minimum target trace floor per controllable axis so
            high-DoF robots maintain full per-joint signal energy.
        ridge: Ridge regularization for local dynamics estimation.
        min_shrinkage: Minimum Ledoit-Wolf covariance shrinkage.
        gather_distributed: If ``True``, gather ``(z_t, action, z_next)`` across
            DDP ranks before estimating covariance and dynamics (matching ``VCRegLoss``).
    """

    def __init__(
        self,
        horizon: int = 5,
        temper_alpha: float = 0.25,
        nullspace_weight: float = 0.50,
        mp_safety: float = 3.2,
        controllable_dim: Optional[int] = None,
        min_var_per_ctrl_dim: float = 0.85,
        ridge: float = 1.0e-3,
        min_shrinkage: float = 1.0e-3,
        gather_distributed: bool = True,
    ) -> None:
        super().__init__()
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}.")
        if temper_alpha < 0.0:
            raise ValueError(f"temper_alpha must be >= 0, got {temper_alpha}.")
        if nullspace_weight < 0.0:
            raise ValueError(f"nullspace_weight must be >= 0, got {nullspace_weight}.")
        if mp_safety <= 0.0:
            raise ValueError(f"mp_safety must be > 0, got {mp_safety}.")
        if controllable_dim is not None and int(controllable_dim) < 1:
            raise ValueError(
                f"controllable_dim must be >= 1 when set, got {controllable_dim}."
            )
        if min_var_per_ctrl_dim <= 0.0:
            raise ValueError(
                f"min_var_per_ctrl_dim must be > 0, got {min_var_per_ctrl_dim}."
            )
        if ridge <= 0.0:
            raise ValueError(f"ridge must be > 0, got {ridge}.")
        if not (0.0 <= min_shrinkage <= 1.0):
            raise ValueError(f"min_shrinkage must be in [0, 1], got {min_shrinkage}.")
        self.horizon = int(horizon)
        self.temper_alpha = float(temper_alpha)
        self.nullspace_weight = float(nullspace_weight)
        self.mp_safety = float(mp_safety)
        self.controllable_dim = controllable_dim
        self.min_var_per_ctrl_dim = float(min_var_per_ctrl_dim)
        self.ridge = float(ridge)
        self.min_shrinkage = float(min_shrinkage)
        self.gather_distributed = bool(gather_distributed)
        self.last_diagnostics: Optional[dict[str, Any]] = None
        self._prev_preproj_basis: Optional[Tensor] = None

    def forward(
        self,
        z_t: Tensor,
        action: Tensor,
        z_next: Tensor,
        *,
        h_t: Optional[Tensor] = None,
        h_next: Optional[Tensor] = None,
        return_diagnostics: bool = False,
    ) -> Tensor | tuple[Tensor, dict[str, Any]]:
        """Compute the Controllability-Gramian regularization loss.

        Args:
            z_t: Current latent representations ``[B, D]``.
            action: Applied continuous or embedded actions ``[B, M]``.
            z_next: Next-step latent representations ``[B, D]``.
            h_t: Optional pre-projector backbone features ``[B, D_pre]`` at step ``t``.
                When both ``h_t`` and ``h_next`` are provided, ``U_ctrl`` is estimated in
                ``O(D_pre)``-invariant pre-projector space and aligned onto canonical
                latent coordinates ``z_t[:, :d_ctrl]``, preventing bottleneck projectors
                from mixing slow high-variance background clutter into ``U_ctrl``.
            h_next: Optional pre-projector backbone features ``[B, D_pre]`` at step ``t+1``.
            return_diagnostics: When ``True``, returns ``(loss, diagnostics_dict)``.

        Returns:
            Scalar loss tensor (or ``(loss, diagnostics_dict)``).
        """
        if (h_t is None) != (h_next is None):
            raise ValueError("h_t and h_next must both be provided or both be None.")
        if h_t is not None and h_next is not None:
            if h_t.ndim != 2 or h_next.ndim != 2 or h_t.shape != h_next.shape:
                raise ValueError(
                    f"h_t and h_next must be matching 2D tensors, got {tuple(h_t.shape)} and {tuple(h_next.shape)}."
                )
            if h_t.shape[0] != z_t.shape[0]:
                raise ValueError(
                    f"Batch size mismatch between z_t ({z_t.shape[0]}) and h_t ({h_t.shape[0]})."
                )

        if self.gather_distributed:
            z_t = torch.cat(all_gather(z_t), dim=0)
            action = torch.cat(all_gather(action), dim=0)
            z_next = torch.cat(all_gather(z_next), dim=0)
            if h_t is not None and h_next is not None:
                h_t = torch.cat(all_gather(h_t), dim=0)
                h_next = torch.cat(all_gather(h_next), dim=0)

        orig_dev = z_t.device
        work_dev = torch.device("cpu") if orig_dev.type == "mps" else orig_dev
        out_dtype = z_t.dtype if z_t.dtype.is_floating_point else torch.float32
        use_preproj = h_t is not None and h_next is not None
        if use_preproj:
            assert h_t is not None and h_next is not None
            with _no_tf32_float64_context():
                h0_raw = h_t.detach().to(device=work_dev, dtype=torch.float64)
                h1_raw = h_next.detach().to(device=work_dev, dtype=torch.float64)
                mu_h_pre = 0.5 * (
                    h0_raw.mean(dim=0, keepdim=True) + h1_raw.mean(dim=0, keepdim=True)
                )
                hc0 = h0_raw - mu_h_pre
                hc1 = h1_raw - mu_h_pre
                cov_h = (hc0.T @ hc0) / float(max(1, h0_raw.shape[0]))
                ev_h, vc_h = torch.linalg.eigh(0.5 * (cov_h + cov_h.T))
                fl_h = max(1.0e-6, 1.0e-6 * float(ev_h.max().clamp(min=0.0).item()))
                mh_inv_sqrt = (
                    vc_h * torch.rsqrt(torch.clamp(ev_h, min=fl_h)).unsqueeze(0)
                ) @ vc_h.T
                hw0 = hc0 @ mh_inv_sqrt
                hw1 = hc1 @ mh_inv_sqrt

            u_hw_raw, evals_h, diag = infer_controllable_subspace(
                hw0,
                action.to(device=work_dev),
                hw1,
                horizon=self.horizon,
                ridge=self.ridge,
                mp_safety=self.mp_safety,
                quenched_var_floor=1.0e-5,
                controllable_dim=self.controllable_dim,
                whiten_input=False,
            )
            d_ctrl = min(int(z_t.shape[1]), int(u_hw_raw.shape[1]))
            u_hw = u_hw_raw[:, :d_ctrl].to(device=work_dev, dtype=torch.float64)
            evals_ctrl = evals_h[:d_ctrl].to(device=work_dev, dtype=torch.float64)
            if d_ctrl > 0 and self._prev_preproj_basis is not None:
                prev_b = self._prev_preproj_basis.to(
                    device=work_dev, dtype=torch.float64
                )
                if prev_b.shape == u_hw.shape:
                    ov = prev_b.T @ u_hw
                    uo, _, vho = torch.linalg.svd(ov, full_matrices=False)
                    u_aligned = u_hw @ (uo @ vho).T
                    blended = 0.75 * prev_b + 0.25 * u_aligned
                    ub, _, vhb = torch.linalg.svd(blended, full_matrices=False)
                    u_hw = ub @ vhb
            if self.training and d_ctrl > 0:
                self._prev_preproj_basis = u_hw.detach().clone()
            u_ctrl = torch.eye(z_t.shape[1], device=work_dev, dtype=torch.float64)[
                :, :d_ctrl
            ]
            diag["active_controllable_dim"] = int(d_ctrl)
        else:
            u_ctrl_t, evals_t, diag = infer_controllable_subspace(
                z_t,
                action,
                z_next,
                horizon=self.horizon,
                ridge=self.ridge,
                mp_safety=self.mp_safety,
                controllable_dim=self.controllable_dim,
            )
            u_ctrl = u_ctrl_t.detach().to(device=work_dev, dtype=torch.float64)
            evals_ctrl = evals_t.detach().to(device=work_dev, dtype=torch.float64)

        with _no_tf32_float64_context():
            z0_64 = z_t.to(device=work_dev, dtype=torch.float64)
            n_samples, dim = z0_64.shape
            cov_shrunk, shrinkage = _ledoit_wolf_covariance(
                z0_64, min_shrinkage=self.min_shrinkage
            )
            d_ctrl = int(u_ctrl.shape[1])

            if d_ctrl > 0:
                s_trace = max(1.0, float(d_ctrl) * self.min_var_per_ctrl_dim)
                l_ref = torch.clamp(torch.median(evals_ctrl).detach(), min=1.0e-8)
                raw_w = 1.0 + self.temper_alpha * torch.log1p(evals_ctrl / l_ref)
                w_ctrl = s_trace * (raw_w / torch.clamp(raw_w.sum(), min=1.0e-8))
                u_det = u_ctrl.detach()
                sigma_target = (u_det * w_ctrl.detach().unsqueeze(0)) @ u_det.T
                sigma_target = 0.5 * (sigma_target + sigma_target.T)
                n_null = dim - d_ctrl
            else:
                # Zero controllable excitation fallback: keep isotropic unit-trace guard without nullspace quenching
                s_trace = 1.0
                w_ctrl = torch.zeros((0,), device=work_dev, dtype=torch.float64)
                u_det = u_ctrl.detach()
                sigma_target = torch.eye(dim, device=work_dev, dtype=torch.float64) * (
                    s_trace / float(dim)
                )
                n_null = 0

            loss_cov64 = F.mse_loss(cov_shrunk, sigma_target)

            loss_align64 = torch.zeros((), device=work_dev, dtype=torch.float64)
            if use_preproj and d_ctrl > 0:
                z1_64 = z_next.to(device=work_dev, dtype=torch.float64)
                s_h0 = hw0 @ u_hw
                s_h1 = hw1 @ u_hw
                cov_sh = (s_h0.T @ s_h0) / float(
                    max(1, n_samples)
                ) + 1.0e-5 * torch.eye(d_ctrl, device=work_dev, dtype=torch.float64)
                ev_sh, vc_sh = torch.linalg.eigh(0.5 * (cov_sh + cov_sh.T))
                mw_sh = (
                    vc_sh * torch.rsqrt(torch.clamp(ev_sh, min=1.0e-6)).unsqueeze(0)
                ) @ vc_sh.T
                scale_w = torch.sqrt(w_ctrl.detach()).unsqueeze(0)
                tgt0 = (s_h0 @ mw_sh) * scale_w
                tgt1 = (s_h1 @ mw_sh) * scale_w
                mu_z = 0.5 * (
                    z0_64.mean(dim=0, keepdim=True) + z1_64.mean(dim=0, keepdim=True)
                )
                zc0 = (z0_64 - mu_z)[:, :d_ctrl]
                zc1 = (z1_64 - mu_z)[:, :d_ctrl]
                loss_align64 = 1.5 * (F.mse_loss(zc0, tgt0) + F.mse_loss(zc1, tgt1))

            if n_null > 0 and self.nullspace_weight > 0.0:
                zc = z0_64 - z0_64.mean(dim=0, keepdim=True)
                proj_ctrl = (zc @ u_det) @ u_det.T
                z_null = zc - proj_ctrl
                loss_null64 = torch.sum(z_null * z_null) / float(n_samples * n_null)
            else:
                loss_null64 = torch.zeros((), device=work_dev, dtype=torch.float64)

            total64 = loss_cov64 + loss_align64 + self.nullspace_weight * loss_null64

        loss_out = total64.to(device=orig_dev, dtype=out_dtype)
        full_diag = dict(diag)
        full_diag.update(
            {
                "loss_total": float(loss_out.detach().item()),
                "loss_cov": float(loss_cov64.detach().item()),
                "loss_align": float(loss_align64.detach().item()),
                "loss_nullspace": float(loss_null64.detach().item()),
                "target_trace": float(s_trace),
                "shrinkage_delta": float(shrinkage),
            }
        )
        self.last_diagnostics = full_diag
        if return_diagnostics:
            return loss_out, full_diag
        return loss_out
