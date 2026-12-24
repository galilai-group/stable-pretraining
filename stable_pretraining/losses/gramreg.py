"""Action-conditioned Controllability-Gramian regularization for world models.

Shapes latent transition representations ``(z_t, action_t, z_{t+1})`` around the
finite-horizon controllability Gramian ``W_H = sum_{k=0}^{H-1} A^k B B^T (A^T)^k``
instead of enforcing an isotropic covariance across all ambient dimensions.
Isotropic targets assign unit variance to uncontrollable background clutter
(``ker W_H``) and under-weight multi-step physical modes relative to 1-step
actuation noise.

``ControllabilityGramRegLoss`` estimates ``O(D)``-invariant precision-studentized
local linear dynamics in ``float64``, separates the actuated subspace ``U_ctrl``
from ``ker W_H`` using an exact Wishart + action-permutation null threshold,
shapes controllable variance via a log-tempered Gramian spectrum at ``O(1)``
per-mode scale across ambient dimensions ``D``, and quenches orthogonal
uncontrollable distractor variance.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ..utils import all_gather, is_dist_avail_and_initialized

_COPRIME_CANDIDATES: tuple[int, ...] = (3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)


def _deterministic_bijection_indices(
    n_samples: int,
    num_permutations: int,
    device: torch.device,
) -> list[Tensor]:
    """Build deterministic fixed-point-free row permutations without touching RNG state."""
    if num_permutations <= 0 or n_samples < 2:
        return []
    base = torch.arange(n_samples, device=device, dtype=torch.long)
    perms: list[Tensor] = []
    used_strides: list[int] = []
    for p in _COPRIME_CANDIDATES:
        if len(perms) >= num_permutations:
            break
        if math.gcd(p, n_samples) == 1 and (p % n_samples) not in (0, 1):
            offset = max(1, (n_samples * (len(perms) + 1)) // (num_permutations + 1))
            perms.append((base * p + offset) % n_samples)
            used_strides.append(p)
    while len(perms) < num_permutations:
        shift = 1 + (len(perms) % (n_samples - 1))
        perms.append((base + shift) % n_samples)
    return perms


def _frob_huber(
    sq_norm: Tensor,
    denom: Tensor,
    beta: float = 2.0,
) -> Tensor:
    """Compute O(D)-invariant Huberized Frobenius MSE ``||M||_F^2 / denom``.

    Equals exact ``sq_norm / denom`` whenever ``sqrt(sq_norm / denom) <= beta``
    (including the entire target and anti-collapse neighborhood), while growing
    linearly in ``||M||_F`` for large initial distractor transients so quartic
    covariance gradients do not poison adaptive optimizer second moments.
    """
    rms = torch.sqrt(torch.clamp(sq_norm, min=0.0) / denom + 1.0e-16)
    return torch.where(
        rms <= beta,
        sq_norm / denom,
        2.0 * beta * rms - (beta * beta),
    )


def _ledoit_wolf_covariance(
    embeddings: Tensor,
    min_shrinkage: float = 1.0e-3,
) -> tuple[Tensor, Tensor]:
    """Compute analytical Ledoit-Wolf (2004) shrinkage covariance in float64.

    Args:
        embeddings: Float64 batch matrix of shape ``[N, D]``.
        min_shrinkage: Minimum shrinkage floor in ``[0, 1]``.

    Returns:
        Tuple ``(shrunk_cov, shrinkage)`` where ``shrunk_cov`` has shape ``[D, D]``
        and ``shrinkage`` is a 0-D ``float64`` tensor on ``embeddings.device``.
    """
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
    target = eye_d * (torch.clamp(mu, min=0.0) + 1.0e-6)

    z2 = zc * zc
    beta_num = (z2.T @ z2) / n_f - s_n.square()
    b2 = torch.sum(beta_num) / (n_f * float(dim))
    rank_floor = max(min_shrinkage, 0.05 if n_samples <= dim else min_shrinkage)
    raw_delta = (b2 / torch.clamp(d2, min=1.0e-16)).detach().clamp(0.0, 1.0)
    shrinkage = torch.where(
        d2.detach() <= 1.0e-16,
        torch.ones((), device=embeddings.device, dtype=torch.float64),
        torch.clamp(raw_delta, min=rank_floor, max=1.0),
    )

    shrunk_cov = (1.0 - shrinkage) * sample_cov + shrinkage * target
    shrunk_cov = 0.5 * (shrunk_cov + shrunk_cov.T)
    return shrunk_cov, shrinkage


def _effective_rank(embeddings: Tensor) -> float:
    """Compute Roy-Vetterli spectral-entropy effective rank ``exp(H(p))``."""
    with torch.no_grad():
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
    scene identity while ignoring intra-episode state motion.

    Args:
        z_seq: Sequence embeddings ``[B, T, D]`` or 2D trajectory ``[T, D]``.

    Returns:
        Scalar ratio in ``[0.0, 1.0]``.
    """
    if z_seq.ndim == 2:
        z_seq = z_seq.unsqueeze(0)
    if z_seq.ndim != 3:
        raise ValueError(
            f"Expected 3D sequence [B, T, D] or 2D [T, D], got shape {tuple(z_seq.shape)}."
        )
    if z_seq.shape[1] < 2:
        return 0.0
    with torch.no_grad():
        z64 = z_seq.detach().to(dtype=torch.float64)
        within_var = torch.mean(torch.var(z64, dim=1, unbiased=False))
        flat = z64.reshape(-1, z64.shape[-1])
        total_var = torch.mean(torch.var(flat, dim=0, unbiased=False))
        if float(total_var.item()) <= 1.0e-15:
            return 0.0
        return float((within_var / total_var).clamp(0.0, 1.0).item())


def _validate_transition_inputs(
    z_t: Tensor,
    action: Tensor,
    z_next: Tensor,
    horizon: int,
) -> tuple[int, int, int]:
    """Validate transition tensor shapes and finite-horizon depth."""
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
    return n_samples, d_amb, m_act


@torch.no_grad()
def _estimate_controllable_subspace_tensors(
    z0: Tensor,
    u0: Tensor,
    z1: Tensor,
    *,
    horizon: int,
    ridge: float,
    mp_safety: float,
    quenched_var_floor: float,
    whiten_input: bool,
    num_permutations: int,
    k_basis: int,
    scale_invariant: bool = True,
) -> dict[str, Tensor]:
    """Estimate SNR controllability spectrum and top-K orthonormal basis with zero device syncs."""
    n_samples, d_amb = z0.shape
    m_act = u0.shape[1]
    work_dev = z0.device

    z_mean = 0.5 * (z0.mean(dim=0, keepdim=True) + z1.mean(dim=0, keepdim=True))
    z0c = z0 - z_mean
    z1c = z1 - z_mean
    u0c = u0 - u0.mean(dim=0, keepdim=True)
    u_var_t = u0c.square().mean()
    u_rms = torch.sqrt(torch.clamp(u_var_t, min=1.0e-8))
    u_std = u0c / u_rms

    eye_d = torch.eye(d_amb, device=work_dev, dtype=torch.float64)
    eye_m = torch.eye(m_act, device=work_dev, dtype=torch.float64)
    eye_dm = torch.eye(d_amb + m_act, device=work_dev, dtype=torch.float64)

    cov_z = (z0c.T @ z0c) / float(n_samples)
    ev_z, vc_z = torch.linalg.eigh(0.5 * (cov_z + cov_z.T))
    ev_z_pos = torch.clamp(ev_z, min=0.0)
    z_mean_var = torch.clamp(ev_z_pos.mean(), min=1.0e-15)
    z_max_var = torch.clamp(ev_z_pos.max(), min=1.0e-15)
    z_med_lo = (d_amb - 1) // 2
    z_med_hi = d_amb // 2
    z_med_var = 0.5 * (ev_z_pos[z_med_lo] + ev_z_pos[z_med_hi])

    # Scale-invariant mode (used by infer_controllable_subspace and ControllabilityRank)
    # scales the dead-zone homogeneously with cov_z so L2-normalized or small-scale
    # embeddings retain identical SNR and rank, while still masking quenched (<1% of peak)
    # shadow modes when >50% of ambient dimensions have been quenched.
    sparse_w = torch.clamp(1.0 - z_med_var / (0.15 * z_max_var), min=0.0, max=1.0)
    idx_min_z = max(0, d_amb - max(n_samples - 1, 1))
    dense_ref = torch.maximum(ev_z_pos[idx_min_z], 2.5e-3 * z_max_var)
    rel_dead = 1.0e-2 * (sparse_w * z_max_var + (1.0 - sparse_w) * dense_ref)
    if scale_invariant:
        dead_floor = rel_dead
    else:
        dead_floor = torch.maximum(
            torch.tensor(
                float(quenched_var_floor), device=work_dev, dtype=torch.float64
            ),
            rel_dead,
        )

    if whiten_input:
        floor_z = torch.maximum(1.0e-3 * z_max_var, dead_floor)
        ev_z_clamped = torch.clamp(ev_z, min=floor_z)
        mz_inv_sqrt = (vc_z * torch.rsqrt(ev_z_clamped).unsqueeze(0)) @ vc_z.T
        mz_sqrt = (vc_z * torch.sqrt(ev_z_clamped).unsqueeze(0)) @ vc_z.T
    else:
        mz_inv_sqrt = eye_d
        mz_sqrt = eye_d

    zw0 = z0c @ mz_inv_sqrt
    reg = torch.cat([zw0, u_std], dim=-1)
    gram = (reg.T @ reg) / float(n_samples) + float(ridge) * eye_dm
    gram = 0.5 * (gram + gram.T)
    weights = torch.linalg.solve(gram, (reg.T @ z1c) / float(n_samples))
    a_hat = weights[:d_amb, :].T @ mz_inv_sqrt
    b_hat = weights[d_amb:, :].T

    # Frisch-Waugh-Lovell orthogonalized action innovation u_perp = u_std - zw0 @ Gamma_{z->u}
    gram_zz = gram[:d_amb, :d_amb]
    gamma_zu = torch.linalg.solve(gram_zz, gram[:d_amb, d_amb:])
    u_perp = u_std - zw0 @ gamma_zu
    gram_uu_cond = (u_perp.T @ u_perp) / float(n_samples) + float(ridge) * eye_m
    gram_uu_cond = 0.5 * (gram_uu_cond + gram_uu_cond.T)

    pred = z0c @ a_hat.T + u_std @ b_hat.T
    resid = z1c - pred

    # Effective degrees of freedom N_dof = N - tr((G + ridge I)^{-1} G)
    ev_gram = torch.clamp(torch.linalg.eigvalsh(gram) - float(ridge), min=0.0)
    df_used = torch.sum(ev_gram / (ev_gram + float(ridge)))
    n_dof = torch.clamp(float(n_samples) - df_used, min=4.0)

    # Outlier-robust, scale-invariant residual precision studentization:
    # Only the top k_pos = min(D, int(n_dof)) eigenvalues of cov_res are observable;
    # the bottom (D - k_pos) zero eigenvalues arise from rank deficiency when n_dof < D
    # and are floored at the median observable positive variance pos_med rather than 0.
    cov_res = (resid.T @ resid) / n_dof
    ev_r, vc_r = torch.linalg.eigh(0.5 * (cov_res + cov_res.T))
    k_pos = torch.clamp(n_dof.to(dtype=torch.long), min=1, max=d_amb)
    start_pos = d_amb - k_pos
    mid_lo = (start_pos + (k_pos - 1) // 2).unsqueeze(0)
    mid_hi = (start_pos + k_pos // 2).unsqueeze(0)
    pos_med = torch.clamp(
        0.5 * (ev_r.gather(0, mid_lo) + ev_r.gather(0, mid_hi)).squeeze(0),
        min=1.0e-12 * z_mean_var,
    )
    underdet = torch.clamp(
        (1.6 * float(d_amb) - n_dof) / (0.6 * float(d_amb)), min=0.0, max=1.0
    )
    base_floor = torch.clamp(
        0.05 * pos_med,
        min=0.11 * dead_floor,
        max=0.75 * dead_floor,
    )
    floor_ev = (1.0 - underdet) * base_floor + underdet * torch.maximum(
        base_floor, pos_med
    )
    idx_all = torch.arange(d_amb, device=work_dev, dtype=torch.long)
    ev_r_reg = torch.where(
        idx_all < start_pos,
        torch.maximum(ev_r, pos_med),
        torch.clamp(ev_r, min=floor_ev),
    )
    m_prec_raw = (vc_r * torch.rsqrt(ev_r_reg).unsqueeze(0)) @ vc_r.T

    w_dead = ev_z_pos / torch.clamp(ev_z_pos + dead_floor, min=1.0e-30)
    p_dead = (vc_z * torch.sqrt(w_dead).unsqueeze(0)) @ vc_z.T
    mp_prod = p_dead @ m_prec_raw @ p_dead
    m_prec = 0.5 * (mp_prod + mp_prod.T)

    # Guard whitened spectral norm of A_hat against transient warm-up bursts
    a_zw = mz_inv_sqrt @ a_hat @ mz_sqrt
    s_max = torch.linalg.svdvals(a_zw)[0]
    scale_a = torch.where(
        s_max > 1.15,
        1.15 / torch.clamp(s_max, min=1.0e-8),
        torch.ones_like(s_max),
    )
    a_hat = a_hat * scale_a

    w_raw = torch.zeros((d_amb, d_amb), device=work_dev, dtype=torch.float64)
    cur = b_hat
    for _ in range(horizon):
        w_raw = w_raw + (cur @ cur.T)
        cur = a_hat @ cur
    w_snr = m_prec @ w_raw @ m_prec
    evals_asc, evecs_asc = torch.linalg.eigh(0.5 * (w_snr + w_snr.T))
    evals_desc = torch.flip(evals_asc.clamp(min=0.0), dims=[0])
    evecs_desc = torch.flip(evecs_asc, dims=[1])

    # Null calibration:
    # 1) Exact 1-step Wishart upper edge on active degrees of freedom D_eff with
    #    Hotelling inverse-Wishart finite-DoF studentization inflation (1 + D_eff/n_dof + (D_eff/n_dof)^2).
    d_eff = torch.clamp(w_dead.sum(), min=1.0)
    ev_uu = torch.clamp(torch.linalg.eigvalsh(gram_uu_cond), min=float(ridge))
    vif_max = 1.0 / torch.clamp(ev_uu.min(), min=0.02)
    ratio_dn = d_eff / n_dof
    hotelling_gain = 1.0 + underdet * (ratio_dn + ratio_dn.square())
    wishart_1step = (
        hotelling_gain
        * vif_max
        * ((torch.sqrt(d_eff) + math.sqrt(float(m_act))) ** 2)
        / n_dof
    )

    s_eff = torch.clamp(s_max * scale_a, min=0.0, max=1.15)
    geom = torch.zeros_like(wishart_1step)
    for step_idx in range(horizon):
        geom = geom + s_eff.pow(2 * step_idx)
    analytical_horizon_edge = wishart_1step * geom

    # 2) Multi-step horizon null edge via deterministic row permutations of u_perp against resid,
    #    augmented by the rank-deficient residual complement when n_dof < D.
    perm_indices = _deterministic_bijection_indices(
        n_samples, num_permutations, work_dev
    )
    rank_def_frac = torch.clamp(1.0 - (n_dof / float(d_amb)), min=0.0, max=1.0)
    if perm_indices:
        resid_scaled = resid * torch.sqrt(float(n_samples) / n_dof)
        perm_tops: list[Tensor] = []
        for idx_p in perm_indices:
            u_p = u_perp.index_select(0, idx_p)
            rhs_p = (u_p.T @ resid_scaled) / float(n_samples)
            b_p = torch.linalg.solve(gram_uu_cond, rhs_p).T
            w_p = torch.zeros((d_amb, d_amb), device=work_dev, dtype=torch.float64)
            cur_p = b_p
            for _ in range(horizon):
                w_p = w_p + (cur_p @ cur_p.T)
                cur_p = a_hat @ cur_p
            w_snr_p = m_prec @ w_p @ m_prec
            ev_p = torch.linalg.eigvalsh(0.5 * (w_snr_p + w_snr_p.T))
            perm_tops.append(hotelling_gain * ev_p[-1].clamp(min=0.0))
        perm_edge = torch.stack(perm_tops).max()
        null_edge = torch.maximum(
            wishart_1step, perm_edge + rank_def_frac * analytical_horizon_edge
        )
    else:
        null_edge = analytical_horizon_edge

    mp_thresh_t = float(mp_safety) * null_edge
    max_ctrl = min(d_amb, m_act * horizon)
    active_all = (evals_desc[:max_ctrl] > mp_thresh_t) & (u_var_t > 1.0e-12)

    # Sign-canonicalized left-to-right reduced QR on top-k_basis candidate directions:
    # the first d columns are identical to QR(cand[:, :d]) without slicing by a synced int.
    u_k, r_k = torch.linalg.qr(m_prec @ evecs_desc[:, :k_basis], mode="reduced")
    sgn = torch.where(
        torch.diagonal(r_k) >= 0.0,
        torch.ones((k_basis,), device=work_dev, dtype=torch.float64),
        -torch.ones((k_basis,), device=work_dev, dtype=torch.float64),
    )
    u_k = u_k * sgn.unsqueeze(0)

    return {
        "u_k": u_k,
        "evals_desc": evals_desc,
        "active_all": active_all,
        "mp_thresh_t": mp_thresh_t,
        "u_var_t": u_var_t,
        "u_std": u_std,
        "u_perp": u_perp,
        "z0c": z0c,
        "z1c": z1c,
        "resid": resid,
    }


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
    num_permutations: int = 4,
    compute_diagnostics: bool = True,
) -> tuple[Tensor, Tensor, dict[str, Any]]:
    """Estimate the ``O(D)``-invariant controllable subspace ``U_ctrl`` and SNR Gramian spectrum.

    Uses state-whitened ridge regression, residual-precision studentization
    ``W_SNR = M W_H M``, and Wishart + orthogonalized action-permutation null
    calibration so high-variance uncontrollable background channels or unrelated
    random actions do not trigger false-positive controllable ranks.

    Args:
        z_t: Current latent representations ``[N, D]``.
        action: Applied actions ``[N, M]``.
        z_next: Next-step latent representations ``[N, D]``.
        horizon: Finite-horizon controllability rollout depth ``H >= 1``.
        ridge: Ridge regularization for local dynamics regression.
        mp_safety: Multiplier applied to the calibrated Wishart/permutation null edge.
        quenched_var_floor: Continuous Lyapunov dead-zone variance scale.
        controllable_dim: Optional fixed controllable rank ``1 <= d <= D``. When
            ``None``, inferred from ``evals_desc > mp_threshold``.
        whiten_input: If ``True``, whiten ``z_t`` prior to ridge regression.
        num_permutations: Number of deterministic orthogonalized-action permutations
            used to calibrate the multi-step horizon null edge (``0`` uses analytical
            geometric scaling).
        compute_diagnostics: If ``True``, populate full scalar diagnostics including
            SVD effective rank and temporal variance fraction.

    Returns:
        Tuple ``(u_ctrl, evals_ctrl, diagnostics)`` where ``u_ctrl`` has orthonormal
        columns ``[D, d_ctrl]`` in ambient latent coordinates and ``evals_ctrl`` gives
        the descending SNR Gramian eigenvalues ``[d_ctrl]``.
    """
    _, d_amb, m_act = _validate_transition_inputs(z_t, action, z_next, horizon)
    if num_permutations < 0:
        raise ValueError(f"num_permutations must be >= 0, got {num_permutations}.")
    if controllable_dim is not None and int(controllable_dim) < 1:
        raise ValueError(
            f"controllable_dim must be >= 1 when set, got {controllable_dim}."
        )

    use_cpu = z_t.device.type == "mps"
    work_dev = torch.device("cpu") if use_cpu else z_t.device
    z0 = z_t.detach().to(device=work_dev, dtype=torch.float64)
    z1 = z_next.detach().to(device=work_dev, dtype=torch.float64)
    u0 = action.detach().to(device=work_dev, dtype=torch.float64)

    k_basis = (
        max(1, min(d_amb, int(controllable_dim)))
        if controllable_dim is not None
        else max(1, min(d_amb, m_act * horizon))
    )
    est = _estimate_controllable_subspace_tensors(
        z0,
        u0,
        z1,
        horizon=horizon,
        ridge=ridge,
        mp_safety=mp_safety,
        quenched_var_floor=quenched_var_floor,
        whiten_input=whiten_input,
        num_permutations=num_permutations,
        k_basis=k_basis,
    )

    d_inf = int(est["active_all"].sum().item())
    d_use = (
        max(1, min(d_amb, int(controllable_dim)))
        if controllable_dim is not None
        else d_inf
    )
    if d_use > 0:
        u_amb = est["u_k"][:, :d_use]
        evals_ctrl = est["evals_desc"][:d_use]
    else:
        u_amb = torch.zeros((d_amb, 0), device=work_dev, dtype=torch.float64)
        evals_ctrl = torch.zeros((0,), device=work_dev, dtype=torch.float64)

    diag: dict[str, Any] = {}
    if compute_diagnostics:
        u_var = float(est["u_var_t"].item())
        z0c = est["z0c"]
        z1c = est["z1c"]
        resid = est["resid"]
        ss_res = torch.sum(resid * resid)
        ss_tot = torch.clamp(torch.sum(z1c * z1c), min=1.0e-12)
        dyn_r2 = float((1.0 - ss_res / ss_tot).clamp(-1.0, 1.0).item())

        tot_u_var = float(est["u_std"].square().mean().clamp(min=1.0e-12).item())
        cond_u_var = float(est["u_perp"].square().mean().clamp(min=0.0).item())
        action_exc_ratio = (
            0.0
            if u_var <= 1.0e-12
            else float(min(1.0, max(0.0, cond_u_var / tot_u_var)))
        )

        if d_use > 0:
            proj_ctrl = (z0c @ u_amb) @ u_amb.T
            z_null = z0c - proj_ctrl
            tot_var = float(z0c.square().sum().clamp(min=1.0e-12).item())
            null_var_ratio = float(
                (z_null.square().sum() / tot_var).clamp(0.0, 1.0).item()
            )
        else:
            null_var_ratio = 1.0

        diag = {
            "controllable_rank": int(d_inf),
            "active_controllable_dim": int(d_use),
            "ambient_dim": int(d_amb),
            "mp_threshold": float(est["mp_thresh_t"].item()),
            "dynamics_r2": dyn_r2,
            "action_excitation_ratio": action_exc_ratio,
            "nullspace_variance_ratio": null_var_ratio,
            "effective_rank": _effective_rank(z0),
            "temporal_variance_fraction": temporal_variance_fraction(
                torch.stack([z0, z1], dim=1)
            ),
            "top_snr_eigenvalue": (
                0.0 if u_var <= 1.0e-12 else float(est["evals_desc"][0].item())
            ),
        }

    out_dtype = z_t.dtype if z_t.dtype.is_floating_point else torch.float32
    return (
        u_amb.to(device=z_t.device, dtype=out_dtype),
        evals_ctrl.to(device=z_t.device, dtype=out_dtype),
        diag,
    )


class ControllabilityGramRegLoss(nn.Module):
    """Action-conditioned Controllability-Gramian covariance regularizer.

    Regularizes transition triplets ``(z_t, action, z_next)`` in action-conditioned
    world models (e.g. ``LeWM``, ``stable-worldmodel``) by shaping latent covariance
    toward a log-tempered controllable spectrum on ``U_ctrl = im(W_SNR)`` while
    quenching orthogonal distractor variance in ``ker(W_SNR)``.

    Note:
        Unlike unconditional single-batch regularizers such as ``VCRegLoss(z)`` or
        ``SlicedEppsPulley(z)``, this loss takes transition triplets
        ``(z_t, action, z_next)`` and scales its covariance and standard-deviation
        terms per controllable mode (or per ambient dimension in the zero-rank
        fallback), keeping ``O(1)`` anti-collapse gradient scale across ambient
        dimensions ``D``.

    Args:
        horizon: Finite-horizon controllability rollout steps ``H >= 1``.
        temper_alpha: Logarithmic tempering strength ``alpha >= 0`` preserving
            multi-step / unstable control directions without ill-conditioning.
        nullspace_weight: Penalty weight on orthogonal uncontrollable variance
            ``||(z - mu)(I - U_ctrl U_ctrl^T)||_F^2 / (N * min(D - d_ctrl, max(d_ctrl, 8)))``,
            keeping total nullspace-to-controllable trace ratio ``O(1)`` across ambient ``D``.
        mp_safety: Calibrated Wishart/permutation SNR threshold multiplier for
            automatic controllable rank discovery when ``controllable_dim=None``.
        controllable_dim: Optional fixed controllable rank ``1 <= d <= D``. When
            ``None`` (default), inferred automatically from the ``W_SNR`` spectrum.
        min_var_per_ctrl_dim: Target variance floor per controllable axis (and per
            ambient axis in the zero-rank fallback).
        ridge: Ridge regularization for local dynamics estimation.
        min_shrinkage: Minimum Ledoit-Wolf covariance shrinkage in ``[0, 1]``.
        gather_distributed: If ``True``, gather ``(z_t, action, z_next)`` across
            DDP ranks before estimating covariance and dynamics. When ``False`` under
            DDP with pre-projector alignment enabled, rank 0 broadcasts the aligned
            pre-projector target basis so ranks never optimize conflicting targets.
        num_permutations: Number of deterministic orthogonalized-action permutations
            used to calibrate the multi-step horizon null threshold.
    """

    _prev_preproj_basis: Tensor
    _prev_preproj_mask: Tensor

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
        num_permutations: int = 4,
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
        if num_permutations < 0:
            raise ValueError(f"num_permutations must be >= 0, got {num_permutations}.")
        self.horizon = int(horizon)
        self.temper_alpha = float(temper_alpha)
        self.nullspace_weight = float(nullspace_weight)
        self.mp_safety = float(mp_safety)
        self.controllable_dim = controllable_dim
        self.min_var_per_ctrl_dim = float(min_var_per_ctrl_dim)
        self.ridge = float(ridge)
        self.min_shrinkage = float(min_shrinkage)
        self.gather_distributed = bool(gather_distributed)
        self.num_permutations = int(num_permutations)
        self.last_diagnostics: Optional[dict[str, Any]] = None
        self.register_buffer(
            "_prev_preproj_basis",
            torch.zeros((0, 0), dtype=torch.float32),
        )
        self.register_buffer(
            "_prev_preproj_mask",
            torch.zeros((0,), dtype=torch.float32),
        )

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        """Resize dynamic pre-projector alignment buffers prior to checkpoint load."""
        basis_key = f"{prefix}_prev_preproj_basis"
        mask_key = f"{prefix}_prev_preproj_mask"
        if basis_key in state_dict:
            incoming_b = state_dict[basis_key]
            if self._prev_preproj_basis.shape != incoming_b.shape:
                self._prev_preproj_basis = torch.zeros_like(
                    incoming_b, device=self._prev_preproj_basis.device
                )
        if mask_key in state_dict:
            incoming_m = state_dict[mask_key]
            if self._prev_preproj_mask.shape != incoming_m.shape:
                self._prev_preproj_mask = torch.zeros_like(
                    incoming_m, device=self._prev_preproj_mask.device
                )
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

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
            z_next: Next-step latent representations ``[B, D]``. When ``h_t`` and
                ``h_next`` are ``None``, ``z_next`` is used under ``torch.no_grad()``
                for subspace identification while covariance and nullspace gradients
                flow into ``z_t``. When ``h_t`` and ``h_next`` are provided,
                pre-projector alignment backpropagates into both ``z_t`` and ``z_next``.
            h_t: Optional pre-projector backbone features ``[B, D_pre]`` at step ``t``.
                When both ``h_t`` and ``h_next`` are provided, ``U_ctrl`` is estimated
                in ``O(D_pre)``-invariant pre-projector space and aligned onto
                canonical latent coordinates ``z_t[:, :d_ctrl]``.
            h_next: Optional pre-projector backbone features ``[B, D_pre]`` at step ``t+1``.
            return_diagnostics: When ``True``, computes scalar diagnostics (including
                SVD effective rank and temporal variance fraction) and returns
                ``(loss, diagnostics_dict)``. When ``False`` (default), executes purely
                on device without ``.item()`` host synchronizations.

        Returns:
            Scalar loss tensor (or ``(loss, diagnostics_dict)`` when
            ``return_diagnostics=True``).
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

        n_samples, dim, m_act = _validate_transition_inputs(
            z_t, action, z_next, self.horizon
        )

        orig_dev = z_t.device
        work_dev = torch.device("cpu") if orig_dev.type == "mps" else orig_dev
        out_dtype = z_t.dtype if z_t.dtype.is_floating_point else torch.float32
        use_preproj = h_t is not None and h_next is not None

        u0_64 = action.detach().to(device=work_dev, dtype=torch.float64)
        z0_det = z_t.detach().to(device=work_dev, dtype=torch.float64)
        z1_det = z_next.detach().to(device=work_dev, dtype=torch.float64)

        if use_preproj:
            assert h_t is not None and h_next is not None
            d_pre = int(h_t.shape[1])
            k_max = (
                max(1, min(dim, d_pre, int(self.controllable_dim)))
                if self.controllable_dim is not None
                else max(1, min(dim, d_pre, m_act * self.horizon))
            )
            with torch.no_grad():
                h0_raw = h_t.detach().to(device=work_dev, dtype=torch.float64)
                h1_raw = h_next.detach().to(device=work_dev, dtype=torch.float64)
                mu_h_pre = 0.5 * (
                    h0_raw.mean(dim=0, keepdim=True) + h1_raw.mean(dim=0, keepdim=True)
                )
                hc0 = h0_raw - mu_h_pre
                hc1 = h1_raw - mu_h_pre
                cov_h = (hc0.T @ hc0) / float(max(1, n_samples))
                ev_h, vc_h = torch.linalg.eigh(0.5 * (cov_h + cov_h.T))
                fl_h = torch.clamp(1.0e-6 * ev_h.max(), min=1.0e-30)
                mh_inv_sqrt = (
                    vc_h * torch.rsqrt(torch.clamp(ev_h, min=fl_h)).unsqueeze(0)
                ) @ vc_h.T
                hw0 = hc0 @ mh_inv_sqrt
                hw1 = hc1 @ mh_inv_sqrt

                est = _estimate_controllable_subspace_tensors(
                    hw0,
                    u0_64,
                    hw1,
                    horizon=self.horizon,
                    ridge=self.ridge,
                    mp_safety=self.mp_safety,
                    quenched_var_floor=1.0e-5,
                    whiten_input=False,
                    num_permutations=self.num_permutations,
                    k_basis=k_max,
                )
                u_hw = est["u_k"]
                evals_k = est["evals_desc"][:k_max]
                if self.controllable_dim is not None:
                    m_k = torch.ones((k_max,), device=work_dev, dtype=torch.float64)
                else:
                    m_k = est["active_all"][:k_max].to(dtype=torch.float64)

                # Block-diagonal Procrustes alignment across rank changes without .item() syncs
                if self._prev_preproj_basis.shape == (
                    d_pre,
                    k_max,
                ) and self._prev_preproj_mask.shape == (k_max,):
                    prev_b = self._prev_preproj_basis.to(
                        device=work_dev, dtype=torch.float64
                    )
                    prev_m = self._prev_preproj_mask.to(
                        device=work_dev, dtype=torch.float64
                    )
                    w_anchor = prev_m
                    left_scale = (m_k * w_anchor).unsqueeze(1)
                    right_scale = m_k.unsqueeze(0)
                    g_mat = left_scale * (
                        prev_b.T @ u_hw
                    ) * right_scale + 10.0 * torch.diag(1.0 - m_k)
                    ug, _, vhg = torch.linalg.svd(g_mat, full_matrices=False)
                    u_aligned = u_hw @ (ug @ vhg).T

                    alpha_prev = prev_m * (1.0 - 0.25 * m_k)
                    alpha_cur = 1.0 - alpha_prev
                    blended = prev_b * alpha_prev.unsqueeze(
                        0
                    ) + u_aligned * alpha_cur.unsqueeze(0)
                    qb, rb = torch.linalg.qr(blended, mode="reduced")
                    sgn_b = torch.where(
                        torch.diagonal(rb) >= 0.0,
                        torch.ones((k_max,), device=work_dev, dtype=torch.float64),
                        -torch.ones((k_max,), device=work_dev, dtype=torch.float64),
                    )
                    u_hw = qb * sgn_b.unsqueeze(0)
                    next_mask = torch.maximum(prev_m, m_k)
                else:
                    next_mask = m_k

                if (
                    self.training
                    and not self.gather_distributed
                    and is_dist_avail_and_initialized()
                ):
                    use_cuda_sync = (
                        orig_dev.type == "cuda"
                        and torch.distributed.get_backend() == "nccl"
                    )
                    sync_dev = orig_dev if use_cuda_sync else torch.device("cpu")
                    packed = (
                        torch.cat([u_hw.reshape(-1), m_k, next_mask, evals_k], dim=0)
                        .to(device=sync_dev)
                        .contiguous()
                    )
                    torch.distributed.broadcast(packed, src=0)
                    packed64 = packed.to(device=work_dev, dtype=torch.float64)
                    n_u = d_pre * k_max
                    u_hw = packed64[:n_u].reshape(d_pre, k_max)
                    m_k = packed64[n_u : n_u + k_max]
                    next_mask = packed64[n_u + k_max : n_u + 2 * k_max]
                    evals_k = packed64[n_u + 2 * k_max : n_u + 3 * k_max]

                if self.training:
                    has_any = next_mask.sum() > 0.5
                    stored_b = u_hw.detach().to(device=orig_dev, dtype=torch.float32)
                    stored_m = next_mask.detach().to(
                        device=orig_dev, dtype=torch.float32
                    )
                    if self._prev_preproj_basis.shape != (d_pre, k_max):
                        self._prev_preproj_basis = torch.zeros(
                            (d_pre, k_max), device=orig_dev, dtype=torch.float32
                        )
                        self._prev_preproj_mask = torch.zeros(
                            (k_max,), device=orig_dev, dtype=torch.float32
                        )
                    self._prev_preproj_basis = torch.where(
                        has_any.to(device=orig_dev),
                        stored_b,
                        self._prev_preproj_basis,
                    )
                    self._prev_preproj_mask = torch.where(
                        has_any.to(device=orig_dev),
                        stored_m,
                        self._prev_preproj_mask,
                    )

                u_det = torch.eye(dim, device=work_dev, dtype=torch.float64)[:, :k_max]
        else:
            k_max = (
                max(1, min(dim, int(self.controllable_dim)))
                if self.controllable_dim is not None
                else max(1, min(dim, m_act * self.horizon))
            )
            with torch.no_grad():
                est = _estimate_controllable_subspace_tensors(
                    z0_det,
                    u0_64,
                    z1_det,
                    horizon=self.horizon,
                    ridge=self.ridge,
                    mp_safety=self.mp_safety,
                    quenched_var_floor=1.0e-2 * self.min_var_per_ctrl_dim,
                    whiten_input=True,
                    num_permutations=self.num_permutations,
                    k_basis=k_max,
                    scale_invariant=False,
                )
                u_det = est["u_k"].detach()
                evals_k = est["evals_desc"][:k_max]
                if self.controllable_dim is not None:
                    m_k = torch.ones((k_max,), device=work_dev, dtype=torch.float64)
                else:
                    m_k = est["active_all"][:k_max].to(dtype=torch.float64)

        z0_64 = z_t.to(device=work_dev, dtype=torch.float64)
        cov_shrunk, shrinkage_t = _ledoit_wolf_covariance(
            z0_64, min_shrinkage=self.min_shrinkage
        )
        zc_64 = z0_64 - z0_64.mean(dim=0, keepdim=True)
        sample_cov = (zc_64.T @ zc_64) / float(max(n_samples - 1, 1))
        sample_cov = 0.5 * (sample_cov + sample_cov.T)
        eye_dim = torch.eye(dim, device=work_dev, dtype=torch.float64)

        d_ctrl_f = m_k.sum()
        has_ctrl = d_ctrl_f > 0.5
        d_safe = torch.clamp(d_ctrl_f, min=1.0)

        # Statistical median of descending active eigenvalues evals_k[:d_ctrl] via device gather
        d_idx = torch.clamp(d_ctrl_f.to(dtype=torch.long), min=1)
        idx_lo = ((d_idx - 1) // 2).unsqueeze(0)
        idx_hi = (d_idx // 2).unsqueeze(0)
        med_ev_ctrl = 0.5 * (
            evals_k.gather(0, idx_lo) + evals_k.gather(0, idx_hi)
        ).squeeze(0)

        s_trace_pos = d_ctrl_f * self.min_var_per_ctrl_dim
        l_ref = torch.clamp(med_ev_ctrl.detach(), min=1.0e-8)
        raw_w = m_k * (1.0 + self.temper_alpha * torch.log1p((evals_k * m_k) / l_ref))
        w_k = (s_trace_pos * (raw_w / torch.clamp(raw_w.sum(), min=1.0e-8))).detach()

        # Controllable branch (d_ctrl > 0):
        # Combine ambient (1 / D^2) covariance matching with dimension-free O(1)
        # controllable-subspace Frobenius + per-mode standard-deviation anti-collapse terms.
        u_active = u_det * m_k.unsqueeze(0)
        sigma_ctrl = (u_active * w_k.unsqueeze(0)) @ u_active.T
        sigma_ctrl = 0.5 * (sigma_ctrl + sigma_ctrl.T)
        amb_mse = F.mse_loss(cov_shrunk, sigma_ctrl)

        proj_raw = u_active.T @ sample_cov @ u_active
        ctrl_mse = _frob_huber(
            (proj_raw - torch.diag(w_k)).square().sum(), d_safe * d_safe
        )
        var_proj = torch.diagonal(proj_raw)
        std_ctrl = (
            m_k
            * F.relu(
                torch.sqrt(w_k + 1.0e-12)
                - torch.sqrt(torch.clamp(var_proj, min=0.0) + 1.0e-4)
            )
        ).sum() / d_safe
        loss_cov_pos = amb_mse + 0.25 * ctrl_mse + std_ctrl

        # Zero-rank fallback (d_ctrl == 0): O(D)-invariant 1/D Frobenius Huber + Stein log-det
        # + sample-covariance RMS std hinge so gradients remain live even below std(z) ~ 1e-6.
        v_min = self.min_var_per_ctrl_dim
        sigma_fall = eye_dim * v_min
        dim_t = torch.tensor(float(dim), device=work_dev, dtype=torch.float64)
        frob_fall = _frob_huber((cov_shrunk - sigma_fall).square().sum(), dim_t)
        eps_ld = 1.0e-3
        scaled_cov = (cov_shrunk + eps_ld * eye_dim) / (v_min + eps_ld)
        _, logabsdet = torch.linalg.slogdet(scaled_cov)
        stein_div = torch.clamp(
            (torch.trace(scaled_cov) - logabsdet) / float(dim) - 1.0,
            min=0.0,
        )
        rms_sample_var = torch.trace(sample_cov) / float(dim)
        std_fall = F.relu(
            math.sqrt(v_min)
            - torch.sqrt(torch.clamp(rms_sample_var, min=0.0) + 1.0e-12)
        )
        loss_cov_zero = frob_fall + 0.5 * stein_div + std_fall

        loss_cov64 = torch.where(has_ctrl, loss_cov_pos, loss_cov_zero)
        s_trace_t = torch.where(
            has_ctrl,
            s_trace_pos,
            torch.full((), float(dim) * v_min, device=work_dev, dtype=torch.float64),
        )

        zero64 = torch.zeros((), device=work_dev, dtype=torch.float64)
        if use_preproj:
            z1_64 = z_next.to(device=work_dev, dtype=torch.float64)
            u_hw_active = u_hw * m_k.unsqueeze(0)
            s_h0 = hw0 @ u_hw_active
            s_h1 = hw1 @ u_hw_active
            eye_k = torch.eye(k_max, device=work_dev, dtype=torch.float64)
            cov_sh = (
                (s_h0.T @ s_h0) / float(max(1, n_samples))
                + torch.diag(1.0 - m_k)
                + 1.0e-5 * eye_k
            )
            ev_sh, vc_sh = torch.linalg.eigh(0.5 * (cov_sh + cov_sh.T))
            mw_sh = (
                vc_sh * torch.rsqrt(torch.clamp(ev_sh, min=1.0e-6)).unsqueeze(0)
            ) @ vc_sh.T
            scale_w = torch.sqrt(w_k).unsqueeze(0)
            tgt0 = (s_h0 @ mw_sh) * scale_w
            tgt1 = (s_h1 @ mw_sh) * scale_w
            mu_z = 0.5 * (
                z0_64.mean(dim=0, keepdim=True) + z1_64.mean(dim=0, keepdim=True)
            )
            zc0 = (z0_64 - mu_z)[:, :k_max] * m_k.unsqueeze(0)
            zc1 = (z1_64 - mu_z)[:, :k_max] * m_k.unsqueeze(0)
            denom_align = float(n_samples) * d_safe
            align_pos = (
                1.5
                * ((zc0 - tgt0).square().sum() + (zc1 - tgt1).square().sum())
                / denom_align
            )
            loss_align64 = torch.where(has_ctrl, align_pos, zero64)
        else:
            loss_align64 = zero64

        if self.nullspace_weight > 0.0:
            zc = z0_64 - z0_64.mean(dim=0, keepdim=True)
            u_active = u_det * m_k.unsqueeze(0)
            proj_ctrl = (zc @ u_active) @ u_active.T
            z_null = zc - proj_ctrl
            n_null_f = float(dim) - d_ctrl_f
            has_null = has_ctrl & (n_null_f > 0.5)
            null_dof = torch.minimum(
                torch.clamp(n_null_f, min=1.0),
                torch.clamp(d_ctrl_f, min=8.0),
            )
            denom_null = float(n_samples) * null_dof
            loss_null64 = torch.where(
                has_null,
                torch.sum(z_null * z_null) / denom_null,
                zero64,
            )
        else:
            loss_null64 = zero64

        total64 = loss_cov64 + loss_align64 + self.nullspace_weight * loss_null64
        loss_out = total64.to(device=orig_dev, dtype=out_dtype)

        if not return_diagnostics:
            self.last_diagnostics = None
            return loss_out

        with torch.no_grad():
            d_inf = int(est["active_all"].sum().item())
            d_active = int(d_ctrl_f.item())
            u_var = float(est["u_var_t"].item())
            resid = est["resid"]
            z1c_est = est["z1c"]
            ss_res = torch.sum(resid * resid)
            ss_tot = torch.clamp(torch.sum(z1c_est * z1c_est), min=1.0e-12)
            dyn_r2 = float((1.0 - ss_res / ss_tot).clamp(-1.0, 1.0).item())
            tot_u_var = float(est["u_std"].square().mean().clamp(min=1.0e-12).item())
            cond_u_var = float(est["u_perp"].square().mean().clamp(min=0.0).item())
            action_exc = (
                0.0
                if u_var <= 1.0e-12
                else float(min(1.0, max(0.0, cond_u_var / tot_u_var)))
            )
            zc_det = z0_det - z0_det.mean(dim=0, keepdim=True)
            if d_active > 0:
                u_act = u_det[:, :d_active]
                z_null_det = zc_det - (zc_det @ u_act) @ u_act.T
                tot_v = float(zc_det.square().sum().clamp(min=1.0e-12).item())
                null_ratio = float(
                    (z_null_det.square().sum() / tot_v).clamp(0.0, 1.0).item()
                )
            else:
                null_ratio = 1.0

            full_diag: dict[str, Any] = {
                "controllable_rank": d_inf,
                "active_controllable_dim": d_active,
                "ambient_dim": int(dim),
                "mp_threshold": float(est["mp_thresh_t"].item()),
                "dynamics_r2": dyn_r2,
                "action_excitation_ratio": action_exc,
                "nullspace_variance_ratio": null_ratio,
                "effective_rank": _effective_rank(z0_det),
                "temporal_variance_fraction": temporal_variance_fraction(
                    torch.stack([z0_det, z1_det], dim=1)
                ),
                "top_snr_eigenvalue": (
                    0.0 if u_var <= 1.0e-12 else float(est["evals_desc"][0].item())
                ),
                "loss_total": float(loss_out.detach().item()),
                "loss_cov": float(loss_cov64.detach().item()),
                "loss_align": float(loss_align64.detach().item()),
                "loss_nullspace": float(loss_null64.detach().item()),
                "target_trace": float(s_trace_t.detach().item()),
                "shrinkage_delta": float(shrinkage_t.detach().item()),
            }
        self.last_diagnostics = full_diag
        return loss_out, full_diag
