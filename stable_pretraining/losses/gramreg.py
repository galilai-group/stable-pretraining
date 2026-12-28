"""Pre-projector Controllability-Gramian regularization for world models."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ..utils import all_gather, is_dist_avail_and_initialized


def _frob_huber(sq_norm: Tensor, denom: float, beta: float = 2.0) -> Tensor:
    rms = torch.sqrt(torch.clamp(sq_norm, min=0.0) / denom + 1.0e-16)
    return torch.where(rms <= beta, sq_norm / denom, 2.0 * beta * rms - beta * beta)


def _ledoit_wolf_covariance(
    embeddings: Tensor, min_shrinkage: float = 1.0e-3
) -> Tensor:
    n_s, dim = embeddings.shape
    zc = embeddings - embeddings.mean(dim=0, keepdim=True)
    sample_cov = 0.5 * ((zc.T @ zc) + (zc.T @ zc).T) / float(max(n_s - 1, 1))
    s_n = (zc.T @ zc) / float(n_s)
    eye_d = torch.eye(dim, device=embeddings.device, dtype=torch.float64)
    d2 = (s_n - eye_d * (torch.trace(s_n) / float(dim))).square().sum() / float(dim)
    target = eye_d * (
        torch.clamp(torch.trace(sample_cov) / float(dim), min=0.0) + 1.0e-6
    )
    b2 = (((zc * zc).T @ (zc * zc)) / float(n_s) - s_n.square()).sum() / float(
        n_s * dim
    )
    floor = max(min_shrinkage, 0.05 if n_s <= dim else min_shrinkage)
    raw = (b2 / torch.clamp(d2, min=1.0e-16)).detach().clamp(floor, 1.0)
    delta = torch.where(d2.detach() <= 1.0e-16, torch.ones_like(raw), raw)
    shrunk = (1.0 - delta) * sample_cov + delta * target
    return 0.5 * (shrunk + shrunk.T)


@torch.no_grad()
def _estimate_preproj_controllable_modes(
    h0: Tensor,
    u0: Tensor,
    h1: Tensor,
    *,
    controllable_dim: int,
    horizon: int,
    ridge: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    n_s, d_pre = h0.shape
    m_act = u0.shape[1]
    dev = h0.device

    mu_h = 0.5 * (h0.mean(0, keepdim=True) + h1.mean(0, keepdim=True))
    hc0, hc1 = h0 - mu_h, h1 - mu_h
    ev_h, vc_h = torch.linalg.eigh(0.5 * ((hc0.T @ hc0) + (hc0.T @ hc0).T) / float(n_s))
    fl_h = torch.clamp(1.0e-6 * ev_h.max(), min=1.0e-30)
    mh_inv_sqrt = (
        vc_h * torch.rsqrt(torch.clamp(ev_h, min=fl_h)).unsqueeze(0)
    ) @ vc_h.T
    hw0, hw1 = hc0 @ mh_inv_sqrt, hc1 @ mh_inv_sqrt

    u0c = u0 - u0.mean(0, keepdim=True)
    u_std = u0c / torch.sqrt(torch.clamp(u0c.square().mean(), min=1.0e-8))
    reg = torch.cat([hw0, u_std], dim=-1)
    gram = (reg.T @ reg) / float(n_s) + ridge * torch.eye(
        d_pre + m_act, device=dev, dtype=torch.float64
    )
    chol_g = torch.linalg.cholesky(0.5 * (gram + gram.T))
    weights = torch.cholesky_solve((reg.T @ hw1) / float(n_s), chol_g)
    a_hat, b_hat = weights[:d_pre, :].T, weights[d_pre:, :].T
    resid = hw1 - (hw0 @ a_hat.T + u_std @ b_hat.T)

    df_used = (
        float(d_pre + m_act)
        - ridge * torch.diagonal(torch.cholesky_inverse(chol_g)).sum()
    )
    n_dof = torch.clamp(float(n_s) - df_used, min=4.0)
    ev_r, vc_r = torch.linalg.eigh(
        0.5 * ((resid.T @ resid) + (resid.T @ resid).T) / n_dof
    )
    k_pos = torch.clamp(n_dof.to(dtype=torch.long), min=1, max=d_pre)
    s_idx = d_pre - k_pos
    pos_med = torch.clamp(
        0.5
        * (
            ev_r.gather(0, (s_idx + (k_pos - 1) // 2).unsqueeze(0))
            + ev_r.gather(0, (s_idx + k_pos // 2).unsqueeze(0))
        ).squeeze(0),
        min=1.0e-12,
    )
    floor_r = torch.clamp(
        torch.clamp(float(d_pre + m_act) / n_dof, 0.05, 1.0) * pos_med, min=ridge
    )
    ev_r_reg = torch.where(
        torch.arange(d_pre, device=dev) < s_idx,
        torch.maximum(ev_r, pos_med),
        torch.clamp(ev_r, min=floor_r),
    )
    m_prec = (vc_r * torch.rsqrt(ev_r_reg).unsqueeze(0)) @ vc_r.T

    v_pow = F.normalize(a_hat.square().sum(dim=0).sqrt() + 1.0e-12, dim=0)
    for _ in range(8):
        v_pow = F.normalize(a_hat.T @ (a_hat @ v_pow), dim=0, eps=1.0e-12)
    s_max = torch.linalg.vector_norm(a_hat @ v_pow)
    a_hat = a_hat * torch.where(
        s_max > 1.15, 1.15 / torch.clamp(s_max, min=1.0e-8), torch.ones_like(s_max)
    )

    w_raw = torch.zeros((d_pre, d_pre), device=dev, dtype=torch.float64)
    cur = b_hat
    for _ in range(horizon):
        w_raw = w_raw + (cur @ cur.T)
        cur = a_hat @ cur
    w_snr = m_prec @ w_raw @ m_prec
    evals_asc, evecs_asc = torch.linalg.eigh(0.5 * (w_snr + w_snr.T))
    evals_k = torch.flip(evals_asc.clamp(min=0.0), dims=[0])[:controllable_dim]
    evecs_k = torch.flip(evecs_asc, dims=[1])[:, :controllable_dim]
    u_hw, r_k = torch.linalg.qr(m_prec @ evecs_k, mode="reduced")
    return (
        hw0,
        hw1,
        u_hw * torch.where(torch.diagonal(r_k) >= 0.0, 1.0, -1.0).unsqueeze(0),
        evals_k,
    )


class ControllabilityGramRegLoss(nn.Module):
    """Pre-projector Controllability-Gramian regularizer for world models :cite:`boissiere2026gramreg,boissiere2026kalmanjepa`.

    Estimates the top-``controllable_dim`` finite-horizon Signal-to-Noise
    Controllability Gramian directions in whitened pre-projector space
    ``(h_t, h_next)``, aligns them onto ``z[:, :controllable_dim]`` with a
    log-tempered variance target, and quenches orthogonal variance in
    ``z_t[:, controllable_dim:]``.

    Args:
        controllable_dim: Required controllable subspace rank ``1 <= k <= min(D, D_pre)``.
        horizon: Finite-horizon controllability rollout depth ``H >= 1``.
        temper_alpha: Logarithmic spectrum tempering weight ``>= 0``.
        nullspace_weight: Penalty weight ``>= 0`` on ``z_t[:, controllable_dim:]``.
        min_var_per_ctrl_dim: Target variance per controllable coordinate ``> 0``.
        ridge: Ridge regularization ``> 0`` for local linear dynamics estimation.
        min_shrinkage: Minimum Ledoit-Wolf covariance shrinkage in ``[0, 1]``.
        gather_distributed: Gather transition batches across DDP ranks when ``True``,
            or broadcast rank 0's target basis in training mode when ``False``.
    """

    _prev_preproj_basis: Tensor

    def __init__(
        self,
        controllable_dim: int,
        *,
        horizon: int = 5,
        temper_alpha: float = 0.25,
        nullspace_weight: float = 0.50,
        min_var_per_ctrl_dim: float = 0.85,
        ridge: float = 1.0e-3,
        min_shrinkage: float = 1.0e-3,
        gather_distributed: bool = True,
    ) -> None:
        super().__init__()
        if isinstance(controllable_dim, bool) or int(controllable_dim) < 1:
            raise ValueError(
                f"controllable_dim must be an int >= 1, got {controllable_dim}."
            )
        if horizon < 1 or temper_alpha < 0.0 or nullspace_weight < 0.0:
            raise ValueError(
                "horizon >= 1, temper_alpha >= 0, and nullspace_weight >= 0 required."
            )
        if (
            min_var_per_ctrl_dim <= 0.0
            or ridge <= 0.0
            or not (0.0 <= min_shrinkage <= 1.0)
        ):
            raise ValueError(
                "min_var_per_ctrl_dim > 0, ridge > 0, and min_shrinkage in [0, 1] required."
            )

        self.controllable_dim = int(controllable_dim)
        self.horizon = int(horizon)
        self.temper_alpha = float(temper_alpha)
        self.nullspace_weight = float(nullspace_weight)
        self.min_var_per_ctrl_dim = float(min_var_per_ctrl_dim)
        self.ridge = float(ridge)
        self.min_shrinkage = float(min_shrinkage)
        self.gather_distributed = bool(gather_distributed)
        self.register_buffer(
            "_prev_preproj_basis", torch.zeros((0, 0), dtype=torch.float32)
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
        key = f"{prefix}_prev_preproj_basis"
        if (
            key in state_dict
            and self._prev_preproj_basis.shape != state_dict[key].shape
        ):
            self._prev_preproj_basis = torch.zeros_like(
                state_dict[key], device=self._prev_preproj_basis.device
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
        self, z_t: Tensor, action: Tensor, z_next: Tensor, h_t: Tensor, h_next: Tensor
    ) -> Tensor:
        if any(x.ndim != 2 for x in (z_t, action, z_next, h_t, h_next)):
            raise ValueError("z_t, action, z_next, h_t, and h_next must be 2D tensors.")
        if (
            z_t.shape != z_next.shape
            or h_t.shape != h_next.shape
            or len({z_t.shape[0], action.shape[0], h_t.shape[0]}) != 1
        ):
            raise ValueError("Shape mismatch across transition inputs.")

        if self.gather_distributed:
            z_t, action, z_next, h_t, h_next = (
                torch.cat(all_gather(x), dim=0)
                for x in (z_t, action, z_next, h_t, h_next)
            )

        n_s, dim = z_t.shape
        d_pre, k = h_t.shape[1], self.controllable_dim
        if n_s < 4 or k > min(dim, d_pre):
            raise ValueError(
                f"Require N >= 4 (got {n_s}) and controllable_dim={k} <= min(D={dim}, D_pre={d_pre})."
            )

        dev = z_t.device
        out_dtype = z_t.dtype if z_t.dtype.is_floating_point else torch.float32

        with torch.no_grad():
            hw0, hw1, u_hw, evals_k = _estimate_preproj_controllable_modes(
                h_t.detach().double(),
                action.detach().double(),
                h_next.detach().double(),
                controllable_dim=k,
                horizon=self.horizon,
                ridge=self.ridge,
            )
            if self._prev_preproj_basis.shape == (d_pre, k):
                prev_b = self._prev_preproj_basis.to(device=dev, dtype=torch.float64)
                ug, _, vhg = torch.linalg.svd(prev_b.T @ u_hw, full_matrices=False)
                qb, rb = torch.linalg.qr(
                    0.75 * prev_b + 0.25 * (u_hw @ (ug @ vhg).T), mode="reduced"
                )
                u_hw = qb * torch.where(torch.diagonal(rb) >= 0.0, 1.0, -1.0).unsqueeze(
                    0
                )

            if (
                self.training
                and not self.gather_distributed
                and is_dist_avail_and_initialized()
            ):
                packed = (
                    torch.cat([u_hw.reshape(-1), evals_k], dim=0)
                    .to(device=dev, dtype=torch.float32)
                    .contiguous()
                )
                torch.distributed.broadcast(packed, src=0)
                packed64 = packed.double()
                u_hw, evals_k = (
                    packed64[: d_pre * k].reshape(d_pre, k),
                    packed64[d_pre * k :],
                )

            if self.training:
                self._prev_preproj_basis = u_hw.detach().to(
                    device=dev, dtype=torch.float32
                )

            med_ev = 0.5 * (evals_k[(k - 1) // 2] + evals_k[k // 2])
            raw_w = 1.0 + self.temper_alpha * torch.log1p(
                evals_k / torch.clamp(med_ev, min=1.0e-8)
            )
            w_k = (float(k) * self.min_var_per_ctrl_dim) * (
                raw_w / torch.clamp(raw_w.sum(), min=1.0e-8)
            )

            s_h0, s_h1 = hw0 @ u_hw, hw1 @ u_hw
            cov_sh = (s_h0.T @ s_h0) / float(n_s) + 1.0e-5 * torch.eye(
                k, device=dev, dtype=torch.float64
            )
            ev_sh, vc_sh = torch.linalg.eigh(0.5 * (cov_sh + cov_sh.T))
            mw_sh = (
                vc_sh * torch.rsqrt(torch.clamp(ev_sh, min=1.0e-6)).unsqueeze(0)
            ) @ vc_sh.T
            tgt0, tgt1 = (
                (s_h0 @ mw_sh) * w_k.sqrt().unsqueeze(0),
                (s_h1 @ mw_sh) * w_k.sqrt().unsqueeze(0),
            )

        z0_64, z1_64 = z_t.double(), z_next.double()
        cov_shrunk = _ledoit_wolf_covariance(z0_64, min_shrinkage=self.min_shrinkage)
        zc_64 = z0_64 - z0_64.mean(0, keepdim=True)
        sample_cov = (
            0.5 * ((zc_64.T @ zc_64) + (zc_64.T @ zc_64).T) / float(max(n_s - 1, 1))
        )

        sigma_ctrl = torch.zeros((dim, dim), device=dev, dtype=torch.float64)
        sigma_ctrl[:k, :k] = torch.diag(w_k)
        proj_raw = sample_cov[:k, :k]
        std_ctrl = F.relu(
            torch.sqrt(w_k + 1.0e-12)
            - torch.sqrt(torch.clamp(torch.diagonal(proj_raw), min=0.0) + 1.0e-4)
        ).mean()
        loss_cov = (
            F.mse_loss(cov_shrunk, sigma_ctrl)
            + 0.25
            * _frob_huber((proj_raw - torch.diag(w_k)).square().sum(), float(k * k))
            + std_ctrl
        )

        mu_z = 0.5 * (z0_64.mean(0, keepdim=True) + z1_64.mean(0, keepdim=True))
        loss_align = (
            1.5
            * (
                ((z0_64 - mu_z)[:, :k] - tgt0).square().sum()
                + ((z1_64 - mu_z)[:, :k] - tgt1).square().sum()
            )
            / float(n_s * k)
        )
        loss_null = (
            zc_64[:, k:].square().sum() / float(n_s * min(dim - k, k))
            if (self.nullspace_weight > 0.0 and dim > k)
            else torch.zeros((), device=dev, dtype=torch.float64)
        )
        return (loss_cov + loss_align + self.nullspace_weight * loss_null).to(
            device=dev, dtype=out_dtype
        )
