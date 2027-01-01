"""5-seed reproducible benchmark comparing LossyMultimodalJEPALoss against symmetric VICReg and linear-split baselines.

Tests three coupled multimodal failure modes on paired asymmetric views:
  1. Unshared private factor recovery (where symmetric cross-modal MSE/VICReg collapses private risk).
  2. Curved shared-to-private leakage stripping (`cos(pi/2 * q) + (q^2 - 1)`, which cheats linear `Cov = 0`).
  3. Boundary-coupled private preservation under `calib_mask_b` and 35% asymmetric sensor blackouts (`gate == 0`).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from stable_pretraining.losses import LossyMultimodalJEPALoss, VCRegLoss, VICRegLoss


def _probe_r2(
    x_tr: torch.Tensor, y_tr: torch.Tensor, x_te: torch.Tensor, y_te: torch.Tensor
) -> float:
    ones_tr = torch.ones((x_tr.size(0), 1), dtype=torch.float64)
    ones_te = torch.ones((x_te.size(0), 1), dtype=torch.float64)
    xa = torch.cat((x_tr.double(), ones_tr), dim=-1)
    reg = 1e-3 * torch.eye(xa.size(1), dtype=torch.float64)
    reg[-1, -1] = 1e-8
    w = torch.linalg.solve(xa.T @ xa + reg, xa.T @ y_tr.double())
    pred = torch.cat((x_te.double(), ones_te), dim=-1) @ w
    ss_res = (y_te.double() - pred).square().sum()
    ss_tot = (
        (y_te.double() - y_te.double().mean(0, keepdim=True))
        .square()
        .sum()
        .clamp_min(1e-8)
    )
    return float((1.0 - ss_res / ss_tot).item())


def run_seed(seed: int, epochs: int = 160) -> dict[str, dict[str, float]]:
    torch.manual_seed(seed)
    n_tr, n_te, d_sh, d_priv = 512, 256, 4, 4
    n = n_tr + n_te
    q = torch.empty(n, d_sh).uniform_(-1.6, 1.6)
    in_contact = q[:, 0] < -0.35
    free_air = (~in_contact).float()
    f_ext = torch.where(
        in_contact.unsqueeze(-1),
        (-0.35 - q[:, :1]).expand(n, d_priv) * 2.5 + 0.8 * torch.randn(n, d_priv),
        0.15 * torch.randn(n, d_priv),
    )
    curved_grav = torch.cos(0.5 * math.pi * q) + 0.65 * (q.square() - 1.0)
    vis_priv = torch.randn(n, d_priv)

    obs_a = torch.cat((q + 0.05 * torch.randn_like(q), vis_priv), dim=-1)
    obs_b = torch.cat((q + 0.05 * torch.randn_like(q), curved_grav + f_ext), dim=-1)

    drop_u = torch.rand(n_tr)
    ga_tr = (drop_u >= 0.20).float()
    gb_tr = ((drop_u < 0.20) | (drop_u >= 0.35)).float()
    xa_tr = torch.where(
        ga_tr.unsqueeze(-1) > 0,
        obs_a[:n_tr],
        torch.full_like(obs_a[:n_tr], float("nan")),
    )
    xb_tr = torch.where(
        gb_tr.unsqueeze(-1) > 0, obs_b[:n_tr], torch.zeros_like(obs_b[:n_tr])
    )

    out: dict[str, dict[str, float]] = {}

    for method in ("symmetric_vicreg", "linear_cov_split", "lossy_multimodal_jepa"):
        torch.manual_seed(seed + 100)
        enc_a = nn.Sequential(nn.Linear(8, 48), nn.SiLU(), nn.Linear(48, d_sh + d_priv))
        enc_b = nn.Sequential(nn.Linear(8, 48), nn.SiLU(), nn.Linear(48, d_sh + d_priv))
        dec_a = nn.Linear(d_sh + d_priv, 8)
        dec_b = nn.Linear(d_sh + d_priv, 8)
        opt = torch.optim.AdamW(
            [
                *enc_a.parameters(),
                *enc_b.parameters(),
                *dec_a.parameters(),
                *dec_b.parameters(),
            ],
            lr=3.5e-3,
        )
        vic = VICRegLoss()
        vcr = VCRegLoss()
        lmj = LossyMultimodalJEPALoss(shared_dim=d_sh, gather_distributed=False)

        xa_clean = torch.nan_to_num(xa_tr, nan=0.0)
        for _ in range(epochs):
            opt.zero_grad()
            if method == "symmetric_vicreg":
                za, zb = enc_a(xa_clean), enc_b(xb_tr)
                loss = vic(za, zb)
            elif method == "linear_cov_split":
                za, zb = enc_a(xa_clean), enc_b(xb_tr)
                sh = 0.5 * (za[:, :d_sh] + zb[:, :d_sh])
                pa, pb = za[:, d_sh:], zb[:, d_sh:]
                sh_c = sh - sh.mean(0, keepdim=True)
                lin_orth = (
                    (sh_c.T @ (pb - pb.mean(0, keepdim=True))) / n_tr
                ).square().sum() / d_priv
                rec = F.mse_loss(
                    dec_a(torch.cat((sh.detach(), pa), -1)), xa_clean
                ) + F.mse_loss(dec_b(torch.cat((sh.detach(), pb), -1)), xb_tr)
                loss = (
                    10.0 * F.mse_loss(za[:, :d_sh], zb[:, :d_sh])
                    + vcr(sh)
                    + vcr(pa)
                    + vcr(pb)
                    + 4.0 * lin_orth
                    + 4.0 * rec
                )
            else:
                za_raw = torch.where(
                    ga_tr.unsqueeze(-1) > 0,
                    enc_a(xa_clean),
                    torch.full((n_tr, 8), float("nan")),
                )
                zb_raw = enc_b(xb_tr)
                l_core, sh, pa, pb = lmj(
                    za_raw,
                    zb_raw,
                    gate_a=ga_tr,
                    gate_b=gb_tr,
                    calib_mask_b=free_air[:n_tr],
                    return_latents=True,
                )
                rec_a = (
                    (
                        ga_tr.unsqueeze(-1)
                        * (dec_a(torch.cat((sh.detach(), pa), -1)) - xa_clean)
                    ).square()
                ).mean()
                rec_b = (
                    (
                        gb_tr.unsqueeze(-1)
                        * (dec_b(torch.cat((sh.detach(), pb), -1)) - xb_tr)
                    ).square()
                ).mean()
                loss = l_core + 4.0 * (rec_a + rec_b)
            loss.backward()
            opt.step()

        with torch.no_grad():
            za_all, zb_all = enc_a(obs_a), enc_b(obs_b)
            if method == "lossy_multimodal_jepa":
                _, sh_all, _, pb_all = lmj(
                    za_all, zb_all, calib_mask_b=free_air, return_latents=True
                )
            elif method == "linear_cov_split":
                sh_all, pb_all = (
                    0.5 * (za_all[:, :d_sh] + zb_all[:, :d_sh]),
                    zb_all[:, d_sh:],
                )
            else:
                sh_all, pb_all = (
                    0.5 * (za_all[:, :d_sh] + zb_all[:, :d_sh]),
                    zb_all[:, d_sh:],
                )

            air_te = ~in_contact[n_tr:]
            air_tr = ~in_contact[:n_tr]
            out[method] = {
                "shared_pose_r2": _probe_r2(
                    sh_all[:n_tr], q[:n_tr], sh_all[n_tr:], q[n_tr:]
                ),
                "private_contact_force_r2": _probe_r2(
                    pb_all[:n_tr], f_ext[:n_tr], pb_all[n_tr:], f_ext[n_tr:]
                ),
                "free_air_gravity_leak_r2": _probe_r2(
                    pb_all[:n_tr][air_tr],
                    curved_grav[:n_tr][air_tr],
                    pb_all[n_tr:][air_te],
                    curved_grav[n_tr:][air_te],
                ),
            }
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 37, 53, 71])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    per_seed = {s: run_seed(s) for s in args.seeds}
    methods = ("symmetric_vicreg", "linear_cov_split", "lossy_multimodal_jepa")
    summary = {}
    for m in methods:
        summary[m] = {
            k: {
                "mean": round(
                    float(
                        torch.tensor([per_seed[s][m][k] for s in args.seeds])
                        .mean()
                        .item()
                    ),
                    4,
                ),
                "std": round(
                    float(
                        torch.tensor([per_seed[s][m][k] for s in args.seeds])
                        .std()
                        .item()
                    ),
                    4,
                ),
            }
            for k in (
                "shared_pose_r2",
                "private_contact_force_r2",
                "free_air_gravity_leak_r2",
            )
        }
        print(f"{m:24s} -> {summary[m]}")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps({"seeds": args.seeds, "summary": summary}, indent=2),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
