"""Benchmark ControllabilityGramRegLoss against pred+IDM, VCRegLoss, and SIGReg."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.neighbors import KNeighborsRegressor

from stable_pretraining.losses import ControllabilityGramRegLoss, VCRegLoss
from stable_pretraining.methods.lejepa.modules import SlicedEppsPulley

WEIGHT_GRID = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)
METHODS = ("pred_only", "pred_idm", "vcreg", "sigreg", "gramreg")


def make_distracted_trajectories(
    n_ep: int,
    horizon: int,
    obs_dim: int,
    clutter: float,
    seed: int,
    mix_q: torch.Tensor | None = None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Generate multi-step episodes of a 4-D coupled plant in slow + Noisy-TV clutter."""
    g = torch.Generator().manual_seed(seed)
    q = (
        torch.linalg.qr(
            torch.randn(obs_dim, obs_dim, generator=g, dtype=torch.float64)
        )[0]
        if mix_q is None
        else mix_q.double()
    )
    a_p = torch.tensor(
        [
            [0.96, 0.12, 0.0, 0.0],
            [-0.10, 0.92, 0.08, 0.0],
            [0.0, 0.0, 0.95, 0.10],
            [0.0, 0.0, -0.08, 0.90],
        ],
        dtype=torch.float64,
    )
    b_p = 0.75 * torch.eye(4, dtype=torch.float64)
    d_slow = (obs_dim - 4) // 2
    d_tv = (obs_dim - 4) - d_slow

    s = torch.randn(n_ep, 4, generator=g, dtype=torch.float64)
    slow = clutter * torch.randn(n_ep, d_slow, generator=g, dtype=torch.float64)
    act = torch.randn(n_ep, horizon, 4, generator=g, dtype=torch.float64)

    obs_seq, state_seq = [], []
    for t in range(horizon + 1):
        tv = clutter * torch.randn(n_ep, d_tv, generator=g, dtype=torch.float64)
        obs_seq.append((torch.cat([s, slow, tv], dim=-1) @ q.T).float())
        state_seq.append(s.float())
        if t < horizon:
            noise_s = 0.03 * torch.randn(n_ep, 4, generator=g, dtype=torch.float64)
            s = s @ a_p.T + act[:, t] @ b_p.T + noise_s
            noise_bg = (
                0.08
                * clutter
                * torch.randn(n_ep, d_slow, generator=g, dtype=torch.float64)
            )
            slow = 0.992 * slow + noise_bg

    data = {
        "obs": torch.stack(obs_seq, 1),
        "action": act.float(),
        "state": torch.stack(state_seq, 1),
    }
    return data, q.float()


class BottleneckWorldModel(nn.Module):
    """Bottleneck encoder + residual transition predictor + inverse-dynamics head."""

    def __init__(self, obs_dim: int, latent_dim: int, action_dim: int = 4) -> None:
        super().__init__()
        self.encoder = nn.Linear(obs_dim, latent_dim, bias=False)
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim + action_dim, 64, bias=False),
            nn.GELU(),
            nn.Linear(64, latent_dim, bias=False),
        )
        self.idm = nn.Linear(2 * latent_dim, action_dim, bias=False)

    def step(self, z_t: torch.Tensor, a_t: torch.Tensor) -> torch.Tensor:
        return z_t + self.predictor(torch.cat([z_t, a_t], dim=-1))


def train_and_evaluate(
    method: str,
    tr: dict[str, torch.Tensor],
    va: dict[str, torch.Tensor],
    obs_dim: int,
    reg_weight: float,
    seed: int,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, float]:
    """Train one configuration and evaluate held-out 15-NN, 5-step rollout, and Ridge R^2."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = BottleneckWorldModel(obs_dim, args.latent_dim).to(device)
    reg_mod: nn.Module | None = None
    if method == "pred_only":
        with torch.no_grad():
            model.encoder.weight.mul_(0.05)
    elif method == "vcreg":
        reg_mod = VCRegLoss(std_coeff=25.0, cov_coeff=1.0).to(device)
    elif method == "sigreg":
        reg_mod = SlicedEppsPulley(num_slices=256).to(device)
    elif method == "gramreg":
        reg_mod = ControllabilityGramRegLoss(
            4, horizon=5, nullspace_weight=1.0, gather_distributed=False
        ).to(device)
    elif method != "pred_idm":
        raise ValueError(f"Unknown method: {method}")

    opt = torch.optim.AdamW(model.parameters(), lr=1.8e-2, weight_decay=2.0e-2)
    x0_all = tr["obs"][:, :-1].reshape(-1, obs_dim).to(device)
    x1_all = tr["obs"][:, 1:].reshape(-1, obs_dim).to(device)
    u_all = tr["action"].reshape(-1, 4).to(device)
    b_gen = torch.Generator().manual_seed(seed + 10_000)

    t0 = time.perf_counter()
    for _ in range(args.steps):
        idx = torch.randint(0, x0_all.shape[0], (args.batch_size,), generator=b_gen).to(
            device
        )
        x0, x1, u0 = x0_all[idx], x1_all[idx], u_all[idx]
        opt.zero_grad()
        z0, z1 = model.encoder(x0), model.encoder(x1)
        loss = F.mse_loss(model.step(z0, u0), z1)
        if method != "pred_only":
            loss = loss + F.mse_loss(model.idm(torch.cat([z0, z1 - z0], dim=-1)), u0)
            if method == "vcreg" and reg_mod is not None:
                loss = loss + reg_weight * 0.5 * (reg_mod(z0) + reg_mod(z1))
            elif method == "sigreg" and reg_mod is not None:
                loss = loss + reg_weight * reg_mod(torch.cat([z0, z1], dim=0))
            elif method == "gramreg" and isinstance(
                reg_mod, ControllabilityGramRegLoss
            ):
                loss = loss + reg_weight * reg_mod(z0, u0, z1, x0, x1)
        if bool(torch.isfinite(loss).item()):
            loss.backward()
            opt.step()
    ms = (time.perf_counter() - t0) * 1000.0 / float(max(args.steps, 1))

    model.eval()
    with torch.no_grad():
        z_tr = model.encoder(tr["obs"].reshape(-1, obs_dim).to(device)).cpu().numpy()
        s_tr = tr["state"].reshape(-1, 4).numpy()
        knn = KNeighborsRegressor(n_neighbors=15, weights="distance").fit(z_tr, s_tr)
        ridge = Ridge(alpha=1.0).fit(z_tr, s_tr)

        e_v, tp1, _ = va["obs"].shape
        z_seq = model.encoder(va["obs"].reshape(-1, obs_dim).to(device)).reshape(
            e_v, tp1, args.latent_dim
        )
        z_va = z_seq.reshape(-1, args.latent_dim).cpu().numpy()
        s_va = va["state"].reshape(-1, 4).numpy()

        z_roll = z_seq[:, 0]
        va_act = va["action"].to(device)
        for h in range(tp1 - 1):
            z_roll = model.step(z_roll, va_act[:, h])

    return {
        "knn_state_r2": float(r2_score(s_va, knn.predict(z_va))),
        "rollout_5step_knn_r2": float(
            r2_score(va["state"][:, -1].numpy(), knn.predict(z_roll.cpu().numpy()))
        ),
        "ridge_state_r2": float(r2_score(s_va, ridge.predict(z_va))),
        "embedding_std": float(
            z_seq.reshape(-1, args.latent_dim).std(0).mean().cpu().item()
        ),
        "ms_per_step": float(ms),
    }


def _agg(vals: list[float]) -> dict[str, float]:
    return {
        "mean": float(statistics.fmean(vals)),
        "std": float(statistics.stdev(vals)) if len(vals) > 1 else 0.0,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--obs-dims", type=int, nargs="+", default=[64, 192])
    p.add_argument("--latent-dim", type=int, default=16)
    p.add_argument("--episodes-train", type=int, default=384)
    p.add_argument("--episodes-val", type=int, default=128)
    p.add_argument("--rollout-horizon", type=int, default=5)
    p.add_argument("--distractor-scale", type=float, default=15.0)
    p.add_argument("--steps", type=int, default=280)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--weight-grid", type=float, nargs="+", default=list(WEIGHT_GRID))
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument(
        "--output", type=Path, default=Path("outputs/gramreg-vs-vcreg-sigreg")
    )
    args = p.parse_args()

    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    report: dict[str, Any] = {
        "config": vars(args) | {"output": str(args.output)},
        "regimes": {},
    }

    for d_obs in args.obs_dims:
        t_tr, t_q = make_distracted_trajectories(
            args.episodes_train, args.rollout_horizon, d_obs, args.distractor_scale, 100
        )
        t_va, _ = make_distracted_trajectories(
            args.episodes_val,
            args.rollout_horizon,
            d_obs,
            args.distractor_scale,
            200,
            t_q,
        )
        best_w: dict[str, float] = {"pred_only": 0.0, "pred_idm": 0.0}
        sweeps: dict[str, dict[str, float]] = {}
        for m in ("vcreg", "sigreg", "gramreg"):
            sc = {
                w: train_and_evaluate(m, t_tr, t_va, d_obs, w, 100, args, device)[
                    "knn_state_r2"
                ]
                for w in args.weight_grid
            }
            best_w[m] = max(sc, key=sc.get)
            sweeps[m] = {f"{w:g}": s for w, s in sc.items()}

        runs: dict[str, list[dict[str, float]]] = {m: [] for m in METHODS}
        for sd in args.seeds:
            tr, mq = make_distracted_trajectories(
                args.episodes_train,
                args.rollout_horizon,
                d_obs,
                args.distractor_scale,
                sd,
            )
            va, _ = make_distracted_trajectories(
                args.episodes_val,
                args.rollout_horizon,
                d_obs,
                args.distractor_scale,
                sd + 1_000,
                mq,
            )
            for m in METHODS:
                runs[m].append(
                    train_and_evaluate(m, tr, va, d_obs, best_w[m], sd, args, device)
                )

        print(
            f"\n=== D_obs = {d_obs} -> D_latent = {args.latent_dim} (controllable_dim = 4, {len(args.seeds)} seeds) ==="
        )
        print(
            f"{'Method':10s} | {'Weight':7s} | {'15-NN State R^2':15s} | {'5-Step NN R^2':15s} | {'Ridge R^2':15s} | {'Emb Std':7s} | {'ms/step':7s}"
        )
        print("-" * 92)
        dim_out: dict[str, Any] = {"weight_sweeps": sweeps, "methods": {}}
        for m in METHODS:
            agg = {k: _agg([r[k] for r in runs[m]]) for k in runs[m][0]}
            dim_out["methods"][m] = {
                "reg_weight": best_w[m],
                "aggregate": agg,
                "per_seed": runs[m],
            }
            print(
                f"{m:10s} | {best_w[m]:7.4f} | "
                f"{agg['knn_state_r2']['mean']:+.3f} +/- {agg['knn_state_r2']['std']:.3f} | "
                f"{agg['rollout_5step_knn_r2']['mean']:+.3f} +/- {agg['rollout_5step_knn_r2']['std']:.3f} | "
                f"{agg['ridge_state_r2']['mean']:+.3f} +/- {agg['ridge_state_r2']['std']:.3f} | "
                f"{agg['embedding_std']['mean']:7.4f} | {agg['ms_per_step']['mean']:7.2f}"
            )
        report["regimes"][f"D_{d_obs}"] = dim_out

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
