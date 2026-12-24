"""Benchmark ControllabilityGramRegLoss against VCRegLoss and SIGReg on distracted world models.

Controllability-Gramian vs. Isotropic Regularization (VCReg / SIGReg)
=====================================================================

Run::

    python benchmarks/world_model/controllability_gramreg_vs_vcreg_sigreg.py \
        --obs-dims 64 192 --seeds 42 43 44 45 46 \
        --output outputs/gramreg-vs-vcreg-sigreg

Compares five configurations on an action-conditioned bottleneck world model
(encoder + residual MLP transition predictor + inverse-dynamics head) trained
without an EMA teacher or target stop-gradient on observations mixing a 4-D
actuated physical plant with ``(D_obs - 4)`` high-variance slow ``AR(1)``
background and i.i.d. Noisy-TV distractor channels:

- ``pred_only``: unregularized forward-prediction MSE only (no regularizer).
- ``vcreg``: :class:`stable_pretraining.losses.VCRegLoss` applied symmetrically
  to ``0.5 * (vc(z_t) + vc(z_{t+1}))``.
- ``sigreg``: :class:`stable_pretraining.methods.lejepa.modules.SlicedEppsPulley`
  applied across transition frames ``cat([z_t, z_{t+1}], dim=0)`` (matching
  :class:`stable_pretraining.losses.LeWMLoss`).
- ``gramreg``: :class:`stable_pretraining.losses.ControllabilityGramRegLoss`
  evaluated strictly on latent triplets ``(z_t, action_t, z_{t+1})`` (no
  pre-projector features ``h_t``).
- ``gramreg_preproj``: :class:`stable_pretraining.losses.ControllabilityGramRegLoss`
  with pre-projector transition anchor ``(h_t, h_{t+1})``.

Evaluates held-out trajectories on:
1. Frozen distance-weighted ``15-NN`` state readout ``R^2`` (probes Euclidean
   latent geometry directly used by latent-L2 MPC planners, without supervised
   feature selection).
2. Frozen ``15-NN`` ``H=5``-step open-loop latent rollout state ``R^2``.
3. Frozen ``Ridge(alpha=1.0)`` linear state readout ``R^2``.
4. ``nullspace_variance_ratio`` (fraction of latent variance in ``ker W_SNR``).
5. Inferred ``controllable_rank``, unconditional ``effective_rank``, and ``embedding_std``.
"""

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

from stable_pretraining.losses import (
    ControllabilityGramRegLoss,
    VCRegLoss,
    infer_controllable_subspace,
)
from stable_pretraining.methods.lejepa.modules import SlicedEppsPulley


def make_distracted_trajectories(
    num_episodes: int,
    horizon_steps: int,
    obs_dim: int,
    distractor_scale: float,
    seed: int,
    mixing_matrix: torch.Tensor | None = None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Generate multi-step episodes of a 4-D coupled plant in high-variance clutter.

    Args:
        num_episodes: Number of independent rollout episodes.
        horizon_steps: Number of transitions per episode (produces ``horizon_steps + 1`` frames).
        obs_dim: Ambient observation dimension ``D_obs >= 8``.
        distractor_scale: Standard deviation multiplier on uncontrollable clutter channels.
        seed: Deterministic generator seed.
        mixing_matrix: Optional shared orthogonal sensor mixing matrix ``[D_obs, D_obs]``.

    Returns:
        Tuple ``(dataset_dict, mixing_matrix)`` where ``obs`` has shape
        ``[E, T+1, D_obs]``, ``action`` has shape ``[E, T, 4]``, and ``state``
        has shape ``[E, T+1, 4]``.
    """
    gen = torch.Generator().manual_seed(seed)
    if mixing_matrix is None:
        q_orth, _ = torch.linalg.qr(
            torch.randn(obs_dim, obs_dim, generator=gen, dtype=torch.float64)
        )
    else:
        q_orth = mixing_matrix.to(dtype=torch.float64)

    a_phys = torch.tensor(
        [
            [0.96, 0.12, 0.00, 0.00],
            [-0.10, 0.92, 0.08, 0.00],
            [0.00, 0.00, 0.95, 0.10],
            [0.00, 0.00, -0.08, 0.90],
        ],
        dtype=torch.float64,
    )
    b_phys = 0.75 * torch.eye(4, dtype=torch.float64)

    d_null = obs_dim - 4
    d_slow = d_null // 2
    d_tv = d_null - d_slow

    s_cur = torch.randn(num_episodes, 4, generator=gen, dtype=torch.float64)
    slow_cur = distractor_scale * torch.randn(
        num_episodes, d_slow, generator=gen, dtype=torch.float64
    )
    actions = torch.randn(
        num_episodes, horizon_steps, 4, generator=gen, dtype=torch.float64
    )

    obs_seq = []
    state_seq = []
    for t in range(horizon_steps + 1):
        tv_cur = distractor_scale * torch.randn(
            num_episodes, d_tv, generator=gen, dtype=torch.float64
        )
        raw = torch.cat([s_cur, slow_cur, tv_cur], dim=-1)
        obs_seq.append((raw @ q_orth.T).to(dtype=torch.float32))
        state_seq.append(s_cur.to(dtype=torch.float32))
        if t < horizon_steps:
            s_cur = (
                s_cur @ a_phys.T
                + actions[:, t] @ b_phys.T
                + 0.03
                * torch.randn(num_episodes, 4, generator=gen, dtype=torch.float64)
            )
            slow_cur = 0.992 * slow_cur + 0.08 * distractor_scale * torch.randn(
                num_episodes, d_slow, generator=gen, dtype=torch.float64
            )

    data = {
        "obs": torch.stack(obs_seq, dim=1),
        "action": actions.to(dtype=torch.float32),
        "state": torch.stack(state_seq, dim=1),
    }
    return data, q_orth.to(dtype=torch.float32)


class BottleneckWorldModel(nn.Module):
    """Bottleneck encoder + action-conditioned residual transition predictor + inverse-dynamics head."""

    def __init__(self, obs_dim: int, latent_dim: int, action_dim: int = 4) -> None:
        super().__init__()
        self.encoder = nn.Linear(obs_dim, latent_dim, bias=False)
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim + action_dim, 64, bias=False),
            nn.GELU(),
            nn.Linear(64, latent_dim, bias=False),
        )
        self.idm = nn.Linear(2 * latent_dim, action_dim, bias=False)

    def forward_transition(
        self, z_t: torch.Tensor, action_t: torch.Tensor
    ) -> torch.Tensor:
        """Predict next latent embedding ``z_{t+1}`` via residual step."""
        return z_t + self.predictor(torch.cat([z_t, action_t], dim=-1))


def train_and_evaluate_method(
    method: str,
    train_data: dict[str, torch.Tensor],
    val_data: dict[str, torch.Tensor],
    *,
    obs_dim: int,
    latent_dim: int,
    steps: int,
    batch_size: int,
    seed: int,
) -> dict[str, float]:
    """Train one world-model regularizer configuration and evaluate held-out diagnostics."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = BottleneckWorldModel(obs_dim=obs_dim, latent_dim=latent_dim, action_dim=4)
    if method == "pred_only":
        with torch.no_grad():
            model.encoder.weight.mul_(0.05)
        reg_module: nn.Module | None = None
        reg_weight = 0.0
    elif method == "vcreg":
        reg_module = VCRegLoss(std_coeff=25.0, cov_coeff=1.0)
        reg_weight = 0.08
    elif method == "sigreg":
        reg_module = SlicedEppsPulley(num_slices=256)
        reg_weight = 0.09
    elif method == "gramreg":
        reg_module = ControllabilityGramRegLoss(
            horizon=5,
            nullspace_weight=2.0,
            gather_distributed=False,
        )
        reg_weight = 0.20
    elif method == "gramreg_preproj":
        reg_module = ControllabilityGramRegLoss(
            horizon=5,
            nullspace_weight=1.2,
            gather_distributed=False,
        )
        reg_weight = 0.50
    else:
        raise ValueError(f"Unknown method: {method}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=1.8e-2, weight_decay=2.0e-2)

    obs_tr = train_data["obs"][:, :-1].reshape(-1, obs_dim)
    obs_next_tr = train_data["obs"][:, 1:].reshape(-1, obs_dim)
    act_tr = train_data["action"].reshape(-1, 4)
    n_transitions = obs_tr.shape[0]
    batch_gen = torch.Generator().manual_seed(seed + 10_000)

    t_start = time.perf_counter()
    nan_steps = 0
    for _ in range(steps):
        idx = torch.randint(
            0, n_transitions, (batch_size,), generator=batch_gen, dtype=torch.long
        )
        x0 = obs_tr.index_select(0, idx)
        x1 = obs_next_tr.index_select(0, idx)
        u0 = act_tr.index_select(0, idx)

        optimizer.zero_grad()
        z0 = model.encoder(x0)
        z1 = model.encoder(x1)
        z1_hat = model.forward_transition(z0, u0)
        loss_pred = F.mse_loss(z1_hat, z1)

        if method == "pred_only":
            total_loss = loss_pred
        else:
            loss_idm = F.mse_loss(model.idm(torch.cat([z0, z1 - z0], dim=-1)), u0)
            if method == "vcreg":
                assert reg_module is not None
                loss_reg = 0.5 * (reg_module(z0) + reg_module(z1))
            elif method == "sigreg":
                assert reg_module is not None
                loss_reg = reg_module(torch.cat([z0, z1], dim=0))
            elif method == "gramreg":
                assert isinstance(reg_module, ControllabilityGramRegLoss)
                loss_reg = reg_module(z0, u0, z1)
            else:
                assert isinstance(reg_module, ControllabilityGramRegLoss)
                loss_reg = reg_module(z0, u0, z1, h_t=x0, h_next=x1)
            total_loss = loss_pred + loss_idm + reg_weight * loss_reg

        if not bool(torch.isfinite(total_loss).item()):
            nan_steps += 1
            continue
        total_loss.backward()
        optimizer.step()

    ms_per_step = (time.perf_counter() - t_start) * 1000.0 / float(max(steps, 1))

    model.eval()
    with torch.no_grad():
        z_train_all = model.encoder(train_data["obs"].reshape(-1, obs_dim))
        s_train_all = train_data["state"].reshape(-1, 4)
        knn_probe = KNeighborsRegressor(n_neighbors=15, weights="distance").fit(
            z_train_all.numpy(), s_train_all.numpy()
        )
        ridge_probe = Ridge(alpha=1.0).fit(z_train_all.numpy(), s_train_all.numpy())

        val_obs = val_data["obs"]
        val_act = val_data["action"]
        val_state = val_data["state"]
        e_val, t_plus_1, _ = val_obs.shape
        t_horizon = t_plus_1 - 1

        z_val_seq = model.encoder(val_obs.reshape(-1, obs_dim)).reshape(
            e_val, t_plus_1, latent_dim
        )
        z_val_flat = z_val_seq.reshape(-1, latent_dim)
        s_val_flat = val_state.reshape(-1, 4)

        knn_state_r2 = float(
            r2_score(s_val_flat.numpy(), knn_probe.predict(z_val_flat.numpy()))
        )
        ridge_state_r2 = float(
            r2_score(s_val_flat.numpy(), ridge_probe.predict(z_val_flat.numpy()))
        )

        # Open-loop H-step latent rollout from t=0 using only actions
        z_roll = z_val_seq[:, 0]
        for h_idx in range(t_horizon):
            z_roll = model.forward_transition(z_roll, val_act[:, h_idx])
        rollout_5step_knn_r2 = float(
            r2_score(val_state[:, -1].numpy(), knn_probe.predict(z_roll.numpy()))
        )

        z0_val = z_val_seq[:, :-1].reshape(-1, latent_dim)
        z1_val = z_val_seq[:, 1:].reshape(-1, latent_dim)
        u_val = val_act.reshape(-1, 4)
        pred_mse = float(
            F.mse_loss(model.forward_transition(z0_val, u_val), z1_val).item()
        )
        shuf_mse = float(
            F.mse_loss(
                model.forward_transition(z0_val, u_val.roll(1, dims=0)), z1_val
            ).item()
        )
        action_ratio = shuf_mse / max(pred_mse, 1.0e-12)

        _, _, diag = infer_controllable_subspace(z0_val, u_val, z1_val, horizon=5)
        emb_std = float(z_val_flat.std(dim=0).mean().item())

    return {
        "knn_state_r2": knn_state_r2,
        "rollout_5step_knn_r2": rollout_5step_knn_r2,
        "ridge_state_r2": ridge_state_r2,
        "nullspace_variance_ratio": float(diag["nullspace_variance_ratio"]),
        "controllable_rank": float(diag["controllable_rank"]),
        "effective_rank": float(diag["effective_rank"]),
        "embedding_std": emb_std,
        "shuffled_over_pred_mse": float(action_ratio),
        "ms_per_step": float(ms_per_step),
        "nan_steps": float(nan_steps),
    }


def _summarize(values: list[float]) -> dict[str, float]:
    return {
        "mean": float(statistics.fmean(values)),
        "std": float(statistics.stdev(values)) if len(values) > 1 else 0.0,
        "median": float(statistics.median(values)),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def main() -> None:
    """Run multi-seed ControllabilityGramRegLoss vs VCRegLoss vs SIGReg benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--obs-dims", type=int, nargs="+", default=[64, 192])
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--episodes-train", type=int, default=384)
    parser.add_argument("--episodes-val", type=int, default=128)
    parser.add_argument("--rollout-horizon", type=int, default=5)
    parser.add_argument("--distractor-scale", type=float, default=15.0)
    parser.add_argument("--steps", type=int, default=280)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/gramreg-vs-vcreg-sigreg"),
    )
    args = parser.parse_args()

    torch.set_num_threads(2)
    methods = ("pred_only", "vcreg", "sigreg", "gramreg", "gramreg_preproj")
    all_results: dict[str, Any] = {
        "config": {
            "obs_dims": args.obs_dims,
            "latent_dim": args.latent_dim,
            "episodes_train": args.episodes_train,
            "episodes_val": args.episodes_val,
            "rollout_horizon": args.rollout_horizon,
            "distractor_scale": args.distractor_scale,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "seeds": args.seeds,
        },
        "regimes": {},
    }

    for obs_dim in args.obs_dims:
        per_method_runs: dict[str, list[dict[str, float]]] = {m: [] for m in methods}
        # Alternate methods within each seed so CPU thermal/cache drift favors no method
        for seed in args.seeds:
            train_data, mix_q = make_distracted_trajectories(
                num_episodes=args.episodes_train,
                horizon_steps=args.rollout_horizon,
                obs_dim=obs_dim,
                distractor_scale=args.distractor_scale,
                seed=seed,
            )
            val_data, _ = make_distracted_trajectories(
                num_episodes=args.episodes_val,
                horizon_steps=args.rollout_horizon,
                obs_dim=obs_dim,
                distractor_scale=args.distractor_scale,
                seed=seed + 1_000,
                mixing_matrix=mix_q,
            )
            for method in methods:
                metrics = train_and_evaluate_method(
                    method,
                    train_data,
                    val_data,
                    obs_dim=obs_dim,
                    latent_dim=args.latent_dim,
                    steps=args.steps,
                    batch_size=args.batch_size,
                    seed=seed,
                )
                per_method_runs[method].append(metrics)

        summary_dim: dict[str, Any] = {}
        print(
            f"\n=== D_obs = {obs_dim} -> D_latent = {args.latent_dim} "
            f"(true rank = 4, {len(args.seeds)} seeds, {args.distractor_scale}x clutter) ==="
        )
        print(
            f"{'Method':16s} | {'15-NN State R^2':15s} | {'5-Step NN R^2':15s} | "
            f"{'Ridge R^2':15s} | {'Ctrl Rank':11s} | {'Eff Rank':11s} | {'Emb Std':8s} | {'ms/step':7s}"
        )
        print("-" * 118)
        for method in methods:
            runs = per_method_runs[method]
            agg = {k: _summarize([r[k] for r in runs]) for k in runs[0]}
            summary_dim[method] = {"aggregate": agg, "per_seed": runs}
            print(
                f"{method:16s} | "
                f"{agg['knn_state_r2']['mean']:+.3f} +/- {agg['knn_state_r2']['std']:.3f} | "
                f"{agg['rollout_5step_knn_r2']['mean']:+.3f} +/- {agg['rollout_5step_knn_r2']['std']:.3f} | "
                f"{agg['ridge_state_r2']['mean']:+.3f} +/- {agg['ridge_state_r2']['std']:.3f} | "
                f"{agg['controllable_rank']['mean']:4.2f} +/- {agg['controllable_rank']['std']:.2f} | "
                f"{agg['effective_rank']['mean']:5.2f} +/- {agg['effective_rank']['std']:.2f} | "
                f"{agg['embedding_std']['mean']:.4f}  | "
                f"{agg['ms_per_step']['mean']:6.2f}"
            )
        all_results["regimes"][f"D_{obs_dim}"] = summary_dim

    args.output.mkdir(parents=True, exist_ok=True)
    out_json = args.output / "metrics.json"
    out_json.write_text(json.dumps(all_results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved full benchmark report to {out_json}")


if __name__ == "__main__":
    main()
