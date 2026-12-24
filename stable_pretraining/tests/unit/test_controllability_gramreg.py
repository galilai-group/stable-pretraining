"""Unit tests for ControllabilityGramRegLoss and ControllabilityRank callback."""

import copy
from datetime import timedelta
import math
from types import SimpleNamespace

import lightning.pytorch as pl
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, TensorDataset

import stable_pretraining as spt
from stable_pretraining.callbacks import ControllabilityRank
from stable_pretraining.callbacks.controllability_rank import _flatten_shape
from stable_pretraining.callbacks.registry import ModuleRegistryCallback
from stable_pretraining.losses import (
    ControllabilityGramRegLoss,
    VCRegLoss,
    infer_controllable_subspace,
    temporal_variance_fraction,
)
import stable_pretraining.losses.gramreg as gramreg_mod
from stable_pretraining.losses.gramreg import (
    _deterministic_bijection_indices,
    _effective_rank,
    _ledoit_wolf_covariance,
)

pytestmark = pytest.mark.unit


def _make_mixed_control_and_distractor_transitions(
    n_samples: int = 256,
    ambient_dim: int = 12,
    ctrl_dim: int = 2,
    action_dim: int = 2,
    distractor_scale: float = 20.0,
    integrator_2step: bool = False,
    seed: int = 17,
):
    """Build controllable linear plant mixed with high-variance slow + Noisy-TV clutter."""
    gen = torch.Generator().manual_seed(seed)
    s_ctrl = torch.randn(n_samples, ctrl_dim, generator=gen, dtype=torch.float64)
    action = torch.randn(n_samples, action_dim, generator=gen, dtype=torch.float64)

    if integrator_2step:
        assert ctrl_dim == 4 and action_dim == 2
        a_true = torch.tensor(
            [
                [1.0, 0.0, 0.85, 0.0],
                [0.0, 1.0, 0.0, 0.85],
                [0.0, 0.0, 0.90, 0.10],
                [0.0, 0.0, 0.0, 0.92],
            ],
            dtype=torch.float64,
        )
        b_true = torch.tensor(
            [[0.0, 0.0], [0.0, 0.0], [0.80, 0.0], [0.10, 0.75]],
            dtype=torch.float64,
        )
    elif ctrl_dim == 2 and action_dim == 2:
        a_true = torch.tensor([[1.15, 0.20], [0.0, 0.92]], dtype=torch.float64)
        b_true = torch.tensor([[0.80, 0.0], [0.15, 0.75]], dtype=torch.float64)
    else:
        a_true = 0.92 * torch.eye(ctrl_dim, dtype=torch.float64)
        a_true[0, 0] = 1.12
        b_true = 0.80 * torch.eye(ctrl_dim, action_dim, dtype=torch.float64)

    noise_ctrl = 0.03 * torch.randn(
        n_samples, ctrl_dim, generator=gen, dtype=torch.float64
    )
    s_ctrl_next = s_ctrl @ a_true.T + action @ b_true.T + noise_ctrl

    d_null = ambient_dim - ctrl_dim
    d_slow = d_null // 2
    d_tv = d_null - d_slow
    slow_t = distractor_scale * torch.randn(
        n_samples, d_slow, generator=gen, dtype=torch.float64
    )
    slow_next = 0.995 * slow_t + 0.05 * torch.randn(
        n_samples, d_slow, generator=gen, dtype=torch.float64
    )
    tv_t = distractor_scale * torch.randn(
        n_samples, d_tv, generator=gen, dtype=torch.float64
    )
    tv_next = distractor_scale * torch.randn(
        n_samples, d_tv, generator=gen, dtype=torch.float64
    )

    raw_t = torch.cat([s_ctrl, slow_t, tv_t], dim=-1)
    raw_next = torch.cat([s_ctrl_next, slow_next, tv_next], dim=-1)

    q_rot, _ = torch.linalg.qr(
        torch.randn(ambient_dim, ambient_dim, generator=gen, dtype=torch.float64)
    )
    z_t = (raw_t @ q_rot.T).to(dtype=torch.float32)
    z_next = (raw_next @ q_rot.T).to(dtype=torch.float32)
    return z_t, action.to(dtype=torch.float32), z_next, q_rot.to(dtype=torch.float32)


def test_orthogonal_invariance_and_exact_marchenko_pastur_rank():
    """Controllable rank discovery and loss must be strictly O(D)-invariant under 20x clutter."""
    z_t, act, z_next, _ = _make_mixed_control_and_distractor_transitions()
    gen = torch.Generator().manual_seed(99)
    r_orth, _ = torch.linalg.qr(torch.randn(12, 12, generator=gen, dtype=torch.float64))
    r_f32 = r_orth.to(dtype=torch.float32)

    loss_fn = ControllabilityGramRegLoss(horizon=5, gather_distributed=False)
    loss_a, diag_a = loss_fn(z_t, act, z_next, return_diagnostics=True)
    loss_b, diag_b = loss_fn(
        z_t @ r_f32.T, act, z_next @ r_f32.T, return_diagnostics=True
    )

    assert diag_a["controllable_rank"] == 2
    assert diag_b["controllable_rank"] == 2
    assert torch.allclose(loss_a, loss_b, atol=1e-5, rtol=1e-5)


def test_independent_random_actions_produce_zero_rank_without_false_positives():
    """Independent random actions (true B=0) return rank 0 at N=2048 and moderate N=128/256 batches."""
    for d_amb, m_act in [(12, 2), (64, 4), (192, 4)]:
        for run_idx in range(8):
            gen = torch.Generator().manual_seed(1000 + 31 * d_amb + run_idx)
            z_t = torch.randn(2048, d_amb, generator=gen, dtype=torch.float32)
            z_next = 0.90 * z_t + 0.435 * torch.randn(
                2048, d_amb, generator=gen, dtype=torch.float32
            )
            unrelated_act = torch.randn(2048, m_act, generator=gen, dtype=torch.float32)
            u_ctrl, evals_ctrl, diag = infer_controllable_subspace(
                z_t, unrelated_act, z_next, horizon=5
            )
            assert diag["controllable_rank"] == 0, (
                f"False positive rank {diag['controllable_rank']} at D={d_amb}, M={m_act}, run={run_idx}"
            )
            assert u_ctrl.shape == (d_amb, 0)
            assert evals_ctrl.numel() == 0

    # Moderate-batch regime where n_dof = N - D - M < D (previously prone to rank-deficient cov_res blow-up)
    for n_s, d_amb, m_act in [(64, 12, 2), (128, 64, 4), (256, 192, 4)]:
        for rho in (0.0, 0.90, 0.995, 1.05):
            gen = torch.Generator().manual_seed(
                5000 + n_s + 7 * d_amb + int(1000 * rho)
            )
            z_t = torch.randn(n_s, d_amb, generator=gen, dtype=torch.float32)
            z_next = rho * z_t + 0.35 * torch.randn(
                n_s, d_amb, generator=gen, dtype=torch.float32
            )
            unrelated_act = torch.randn(n_s, m_act, generator=gen, dtype=torch.float32)
            _, _, diag = infer_controllable_subspace(
                z_t, unrelated_act, z_next, horizon=5
            )
            assert diag["controllable_rank"] == 0, (
                f"False positive rank {diag['controllable_rank']} at N={n_s}, D={d_amb}, rho={rho}"
            )


def test_known_controllable_rank_recovery_at_d64_and_d192():
    """Known true rank 4 is recovered exactly at D=64 and D=192 (both direct and 2-step integrator)."""
    configs = [
        (512, 64, 4, 4, False),
        (1024, 192, 4, 4, False),
        (1024, 192, 4, 2, True),
    ]
    for n_s, d_amb, d_true, m_act, is_integrator in configs:
        for seed in (401, 402, 403):
            z_t, act, z_next, _ = _make_mixed_control_and_distractor_transitions(
                n_samples=n_s,
                ambient_dim=d_amb,
                ctrl_dim=d_true,
                action_dim=m_act,
                distractor_scale=20.0,
                integrator_2step=is_integrator,
                seed=seed,
            )
            u_ctrl, evals_ctrl, diag = infer_controllable_subspace(
                z_t, act, z_next, horizon=5
            )
            assert diag["controllable_rank"] == d_true
            assert u_ctrl.shape == (d_amb, d_true)
            assert evals_ctrl.shape == (d_true,)

    # Scale invariance across L2-sphere (1/sqrt(D)) and small-init (0.01x) embeddings for ControllabilityRank
    z_192, act_192, zn_192, _ = _make_mixed_control_and_distractor_transitions(
        n_samples=1024,
        ambient_dim=192,
        ctrl_dim=4,
        action_dim=4,
        distractor_scale=20.0,
        seed=411,
    )
    _, _, diag_unit = infer_controllable_subspace(z_192, act_192, zn_192, horizon=5)
    for scale in (1.0 / math.sqrt(192.0), 0.01):
        _, _, diag_scaled = infer_controllable_subspace(
            scale * z_192, act_192, scale * zn_192, horizon=5
        )
        assert diag_scaled["controllable_rank"] == 4
        assert diag_scaled["top_snr_eigenvalue"] == pytest.approx(
            diag_unit["top_snr_eigenvalue"], rel=1e-3
        )


def test_rescaled_collapse_loss_and_d192_joint_training_prevents_collapse():
    """Collapse penalty stays O(1) at D=192 and prevents encoder-predictor collapse where unregularized MSE collapses."""
    loss_rank0 = ControllabilityGramRegLoss(horizon=5, gather_distributed=False)
    loss_rank4 = ControllabilityGramRegLoss(
        horizon=5, controllable_dim=4, gather_distributed=False
    )

    for d_amb in (12, 64, 192):
        z_collapsed = torch.zeros(64, d_amb, dtype=torch.float32)
        act_rand = torch.randn(64, 4, dtype=torch.float32)
        val_r0 = float(loss_rank0(z_collapsed, act_rand, z_collapsed).item())
        val_r4 = float(loss_rank4(z_collapsed, act_rand, z_collapsed).item())
        assert val_r0 > 0.85
        assert val_r4 > 0.85

    # Verify non-zero anti-collapse gradient even deep in the std(z) ~ 1e-5 zero-rank regime
    g_tiny = torch.Generator().manual_seed(71)
    z_tiny = (
        1.0e-5 * torch.randn(64, 192, generator=g_tiny, dtype=torch.float32)
    ).requires_grad_(True)
    act_tiny = torch.randn(64, 4, generator=g_tiny, dtype=torch.float32)
    loss_tiny = loss_rank0(z_tiny, act_tiny, z_tiny.detach())
    loss_tiny.backward()
    assert z_tiny.grad is not None and float(z_tiny.grad.norm().item()) > 1.0e-3

    # Joint encoder + predictor training at D=192 with prediction MSE loss (no EMA / stop-grad)
    gen = torch.Generator().manual_seed(2026)
    n_tot, d_amb, d_ctrl, m_act = 1152, 192, 4, 4
    s_ctrl = torch.randn(n_tot, d_ctrl, generator=gen, dtype=torch.float64)
    act_all64 = torch.randn(n_tot, m_act, generator=gen, dtype=torch.float64)
    a_true = 0.90 * torch.eye(d_ctrl, dtype=torch.float64)
    b_true = 0.80 * torch.eye(d_ctrl, m_act, dtype=torch.float64)
    s_next = (
        s_ctrl @ a_true.T
        + act_all64 @ b_true.T
        + 0.03 * torch.randn(n_tot, d_ctrl, generator=gen, dtype=torch.float64)
    )
    tv0 = 3.0 * torch.randn(n_tot, d_amb - d_ctrl, generator=gen, dtype=torch.float64)
    tv1 = 3.0 * torch.randn(n_tot, d_amb - d_ctrl, generator=gen, dtype=torch.float64)
    q_rot, _ = torch.linalg.qr(
        torch.randn(d_amb, d_amb, generator=gen, dtype=torch.float64)
    )
    x_all = (torch.cat([s_ctrl, tv0], dim=-1) @ q_rot.T).to(dtype=torch.float32)
    x_next_all = (torch.cat([s_next, tv1], dim=-1) @ q_rot.T).to(dtype=torch.float32)
    act_all = act_all64.to(dtype=torch.float32)
    s_all = s_ctrl.to(dtype=torch.float32)

    x_tr, act_tr, xn_tr, s_tr = (
        x_all[:1024],
        act_all[:1024],
        x_next_all[:1024],
        s_all[:1024],
    )
    x_va, xn_va, s_va = x_all[1024:], x_next_all[1024:], s_all[1024:]

    def _train_d192(with_gramreg: bool):
        torch.manual_seed(11)
        enc = nn.Linear(192, 192, bias=False)
        pred = nn.Linear(192 + 4, 192, bias=False)
        reg_fn = ControllabilityGramRegLoss(
            horizon=5, nullspace_weight=1.5, gather_distributed=False
        )
        opt = torch.optim.AdamW(
            list(enc.parameters()) + list(pred.parameters()),
            lr=2.0e-2,
            weight_decay=5.0e-2,
        )
        for _ in range(300):
            opt.zero_grad()
            z0, z1 = enc(x_tr), enc(xn_tr)
            loss = F.mse_loss(pred(torch.cat([z0, act_tr], dim=-1)), z1)
            if with_gramreg:
                loss = loss + reg_fn(z0, act_tr, z1)
            loss.backward()
            opt.step()

        with torch.no_grad():
            z_tr = enc(x_tr)
            z_va = enc(x_va)
            _ = enc(xn_va)
            rms = float((z_va - z_va.mean(0)).square().sum(dim=-1).mean().sqrt().item())
            _, _, diag = infer_controllable_subspace(z_tr, act_tr, enc(xn_tr))
            probe = Ridge(alpha=1.0).fit(z_tr.numpy(), s_tr.numpy())
            r2 = float(r2_score(s_va.numpy(), probe.predict(z_va.numpy())))
        return rms, r2, diag

    rms_unreg, r2_unreg, _ = _train_d192(with_gramreg=False)
    rms_gram, r2_gram, diag_gram = _train_d192(with_gramreg=True)

    # Prediction-only baseline collapses toward zero scale and fails regularized linear readout
    assert rms_unreg < 0.05
    assert r2_unreg < 0.25

    # Rescaled ControllabilityGramRegLoss prevents collapse, recovers rank 4, and quenches distractors
    assert rms_gram > 1.50
    assert diag_gram["controllable_rank"] == 4
    assert diag_gram["nullspace_variance_ratio"] < 0.30
    assert r2_gram > 0.96


def test_float32_matmul_precision_global_state_preserved():
    """Calling GramReg utilities must never mutate torch.get_float32_matmul_precision()."""
    prev_precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("medium")
        z_t, act, z_next, _ = _make_mixed_control_and_distractor_transitions(
            n_samples=64
        )
        loss_fn = ControllabilityGramRegLoss(horizon=4, gather_distributed=False)
        _ = loss_fn(z_t, act, z_next, return_diagnostics=True)
        _ = loss_fn(z_t[:, :4], act, z_next[:, :4], h_t=z_t, h_next=z_next)
        _ = infer_controllable_subspace(z_t, act, z_next, horizon=4)
        _ = temporal_variance_fraction(torch.stack([z_t, z_next], dim=1))
        assert torch.get_float32_matmul_precision() == "medium"
    finally:
        torch.set_float32_matmul_precision(prev_precision)


def test_forward_skips_diagnostics_and_item_syncs_when_not_requested(monkeypatch):
    """When return_diagnostics=False, forward executes zero .item() syncs, SVDs, or temporal variance calls."""
    h_t, act, h_next, _ = _make_mixed_control_and_distractor_transitions(n_samples=64)
    z_t = h_t[:, :4].clone().requires_grad_(True)
    z_next = h_next[:, :4].clone().requires_grad_(True)

    loss_fn = ControllabilityGramRegLoss(horizon=4, gather_distributed=False)

    def _forbid(*_args, **_kwargs):
        raise AssertionError(
            "Diagnostic or .item() sync called with return_diagnostics=False"
        )

    monkeypatch.setattr(torch.Tensor, "item", _forbid)
    monkeypatch.setattr(gramreg_mod, "_effective_rank", _forbid)
    monkeypatch.setattr(gramreg_mod, "temporal_variance_fraction", _forbid)

    loss_std = loss_fn(z_t, act, z_next, return_diagnostics=False)
    loss_std.backward()
    assert loss_fn.last_diagnostics is None

    z_t.grad = None
    z_next.grad = None
    loss_pre = loss_fn(
        z_t, act, z_next, h_t=h_t, h_next=h_next, return_diagnostics=False
    )
    loss_pre.backward()
    assert loss_fn.last_diagnostics is None


def test_preprojector_state_dict_checkpoint_resume_and_rank_change_continuity():
    """_prev_preproj_basis persists in state_dict across resume and maintains sign continuity across rank changes."""
    h_t, act, h_next, _ = _make_mixed_control_and_distractor_transitions(
        n_samples=256, ambient_dim=12, ctrl_dim=2, action_dim=2, seed=91
    )
    z0 = h_t[:, :4].clone().requires_grad_(True)
    z1 = h_next[:, :4].clone().requires_grad_(True)

    loss_ref = ControllabilityGramRegLoss(horizon=4, gather_distributed=False)
    for step_idx in range(3):
        sl = slice(step_idx * 64, (step_idx + 1) * 64)
        _ = loss_ref(z0[sl], act[sl], z1[sl], h_t=h_t[sl], h_next=h_next[sl])

    ckpt = copy.deepcopy(loss_ref.state_dict())
    assert "_prev_preproj_basis" in ckpt
    assert "_prev_preproj_mask" in ckpt
    assert ckpt["_prev_preproj_basis"].shape == (12, 4)

    # Load into fresh module (initially 0x0 buffer) with strict=True and compare resumed step
    loss_resumed = ControllabilityGramRegLoss(horizon=4, gather_distributed=False)
    loss_resumed.load_state_dict(ckpt, strict=True)

    z0_a = z0[192:256].detach().clone().requires_grad_(True)
    z1_a = z1[192:256].detach().clone().requires_grad_(True)
    z0_b = z0[192:256].detach().clone().requires_grad_(True)
    z1_b = z1[192:256].detach().clone().requires_grad_(True)

    # Negate pre-projector features on step 4 so an unanchored fresh module flips QR sign,
    # whereas the resumed module preserves the checkpointed basis orientation!
    h_neg0 = -h_t[192:256]
    h_neg1 = -h_next[192:256]
    out_ref = loss_ref(z0_a, act[192:256], z1_a, h_t=h_neg0, h_next=h_neg1)
    out_res = loss_resumed(z0_b, act[192:256], z1_b, h_t=h_neg0, h_next=h_neg1)
    out_ref.backward()
    out_res.backward()

    torch.testing.assert_close(out_res, out_ref, rtol=0, atol=0)
    torch.testing.assert_close(z0_b.grad, z0_a.grad, rtol=0, atol=0)
    torch.testing.assert_close(
        loss_resumed._prev_preproj_basis, loss_ref._prev_preproj_basis, rtol=0, atol=0
    )

    # Rank-change continuity test (rank 2 -> rank 3 -> rank 2 without resetting basis)
    gen = torch.Generator().manual_seed(303)
    n_rc = 512
    s3 = torch.randn(n_rc, 3, generator=gen, dtype=torch.float32)
    a3 = torch.randn(n_rc, 3, generator=gen, dtype=torch.float32)
    clutter = 5.0 * torch.randn(n_rc, 9, generator=gen, dtype=torch.float32)
    h_base0 = torch.cat([s3, clutter], dim=-1)

    # Batch 1: only 2 action channels excite state (true rank 2)
    s3_next_r2 = (
        0.9 * s3
        + torch.stack([0.8 * a3[:, 0], 0.8 * a3[:, 1], torch.zeros(n_rc)], dim=-1)
        + 0.02 * torch.randn(n_rc, 3, generator=gen)
    )
    h_next_r2 = torch.cat(
        [s3_next_r2, 0.99 * clutter + 0.05 * torch.randn(n_rc, 9, generator=gen)],
        dim=-1,
    )

    # Batch 2: all 3 action channels excite state (true rank 3)
    s3_next_r3 = 0.9 * s3 + 0.8 * a3 + 0.02 * torch.randn(n_rc, 3, generator=gen)
    h_next_r3 = torch.cat(
        [s3_next_r3, 0.99 * clutter + 0.05 * torch.randn(n_rc, 9, generator=gen)],
        dim=-1,
    )

    loss_rc = ControllabilityGramRegLoss(horizon=3, gather_distributed=False)
    z_dummy0 = torch.randn(n_rc, 6, generator=gen)
    z_dummy1 = torch.randn(n_rc, 6, generator=gen)

    _, d_step1 = loss_rc(
        z_dummy0, a3, z_dummy1, h_t=h_base0, h_next=h_next_r2, return_diagnostics=True
    )
    basis_after_r2 = loss_rc._prev_preproj_basis[:, :2].clone()
    assert d_step1["controllable_rank"] == 2

    _, d_step2 = loss_rc(
        z_dummy0, a3, z_dummy1, h_t=-h_base0, h_next=-h_next_r3, return_diagnostics=True
    )
    basis_after_r3 = loss_rc._prev_preproj_basis[:, :2].clone()
    assert d_step2["controllable_rank"] == 3
    # First 2 anchored columns must keep positive cosine similarity (> 0.95) across 2 -> 3 transition
    cos_2_to_3 = (basis_after_r2 * basis_after_r3).sum(dim=0)
    assert torch.all(cos_2_to_3 > 0.95)

    _, d_step3 = loss_rc(
        z_dummy0, a3, z_dummy1, h_t=h_base0, h_next=h_next_r2, return_diagnostics=True
    )
    basis_back_r2 = loss_rc._prev_preproj_basis[:, :2].clone()
    assert d_step3["controllable_rank"] == 2
    cos_3_to_2 = (basis_after_r3 * basis_back_r2).sum(dim=0)
    assert torch.all(cos_3_to_2 > 0.95)


def _ddp_gramreg_worker(rank: int, rendezvous: str) -> None:
    """Two-process Gloo worker checking loss/gradient parity and gather_distributed=False basis sync."""
    torch.set_num_threads(1)
    z_full, act_full, zn_full, _ = _make_mixed_control_and_distractor_transitions(
        n_samples=128, ambient_dim=12, ctrl_dim=2, action_dim=2, seed=515
    )

    # Single-process global-batch reference (both direct inputs and DDP module parameter grads)
    torch.manual_seed(808)
    ref_enc = nn.Linear(12, 6, bias=False)
    ref_loss_fn = ControllabilityGramRegLoss(horizon=4, gather_distributed=False)
    z0_global = z_full.detach().clone().requires_grad_(True)
    expected_loss = ref_loss_fn(z0_global, act_full, zn_full)
    (expected_g0,) = torch.autograd.grad(expected_loss, (z0_global,))

    ref_out0 = ref_enc(z_full)
    ref_out1 = ref_enc(zn_full)
    ref_preproj_fn = ControllabilityGramRegLoss(horizon=4, gather_distributed=False)
    ref_mod_loss = ref_preproj_fn(
        ref_out0, act_full, ref_out1, h_t=z_full, h_next=zn_full
    )
    ref_mod_loss.backward()
    expected_weight_grad = ref_enc.weight.grad.detach().clone()

    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=45),
    )

    # Run the body in its own function so its DDP model is freed before the
    # process group is destroyed (its destructor can hang the worker at exit).
    def _run() -> None:
        sl = slice(0, 64) if rank == 0 else slice(64, 128)
        z0_loc = z_full[sl].detach().clone().requires_grad_(True)
        z1_loc = zn_full[sl].detach().clone()
        act_loc = act_full[sl].detach().clone()

        ddp_loss_fn = ControllabilityGramRegLoss(horizon=4, gather_distributed=True)
        actual_loss = ddp_loss_fn(z0_loc, act_loc, z1_loc)
        (actual_g0,) = torch.autograd.grad(actual_loss, (z0_loc,))

        torch.testing.assert_close(actual_loss, expected_loss, atol=1e-5, rtol=1e-5)
        # all_gather backward sums across ranks; DDP divides parameter gradients by world_size=2
        torch.testing.assert_close(
            actual_g0 / 2.0, expected_g0[sl], atol=1e-5, rtol=1e-5
        )

        # Full DDP parameter gradient check with pre-projector alignment enabled
        torch.manual_seed(808)
        loc_enc = DDP(nn.Linear(12, 6, bias=False))
        ddp_preproj_fn = ControllabilityGramRegLoss(horizon=4, gather_distributed=True)
        loc_loss = ddp_preproj_fn(
            loc_enc(z_full[sl]),
            act_loc,
            loc_enc(zn_full[sl]),
            h_t=z_full[sl],
            h_next=zn_full[sl],
        )
        loc_loss.backward()
        torch.testing.assert_close(
            loc_enc.module.weight.grad, expected_weight_grad, atol=1e-5, rtol=1e-5
        )

        # gather_distributed=False: rank 0 broadcasts pre-projector target basis so ranks never conflict
        local_only_fn = ControllabilityGramRegLoss(horizon=4, gather_distributed=False)
        sign = 1.0 if rank == 0 else -1.0
        _ = local_only_fn(
            loc_enc.module(z_full[sl]).detach(),
            act_loc,
            loc_enc.module(zn_full[sl]).detach(),
            h_t=sign * z_full[sl],
            h_next=sign * zn_full[sl],
        )
        gathered_bases = [
            torch.zeros_like(local_only_fn._prev_preproj_basis) for _ in range(2)
        ]
        dist.all_gather(gathered_bases, local_only_fn._prev_preproj_basis)
        torch.testing.assert_close(gathered_bases[0], gathered_bases[1], rtol=0, atol=0)

    try:
        _run()
    finally:
        dist.destroy_process_group()


@pytest.mark.distributed
def test_two_process_ddp_loss_and_gradient_parity(tmp_path):
    """Two-process DDP matches single-process global loss/gradients and syncs preproj basis when ungathered."""
    mp.spawn(
        _ddp_gramreg_worker,
        args=((tmp_path / "rendezvous").as_uri(),),
        nprocs=2,
    )


def test_gramreg_quenches_distractor_nullspace_unlike_isotropic_vcreg():
    """Intent test: linear projector trained with GramReg quenches 20x distractors while keeping R^2 > 0.96."""
    z_t, act, z_next, q_rot = _make_mixed_control_and_distractor_transitions(
        n_samples=320
    )
    s_true = (z_t @ q_rot)[:, :2]

    torch.manual_seed(42)
    proj_gram = torch.nn.Linear(12, 8, bias=False)
    proj_vcreg = torch.nn.Linear(12, 8, bias=False)
    proj_vcreg.load_state_dict(proj_gram.state_dict())

    pred_gram = torch.nn.Linear(8 + 2, 8)
    pred_vcreg = torch.nn.Linear(8 + 2, 8)
    pred_vcreg.load_state_dict(pred_gram.state_dict())

    idm_gram = torch.nn.Linear(16, 2)
    idm_vcreg = torch.nn.Linear(16, 2)
    idm_vcreg.load_state_dict(idm_gram.state_dict())

    gram_loss = ControllabilityGramRegLoss(
        horizon=5, nullspace_weight=0.8, gather_distributed=False
    )
    vc_loss = VCRegLoss(std_coeff=25.0, cov_coeff=1.0)

    opt_g = torch.optim.Adam(
        list(proj_gram.parameters())
        + list(pred_gram.parameters())
        + list(idm_gram.parameters()),
        lr=3e-2,
    )
    opt_v = torch.optim.Adam(
        list(proj_vcreg.parameters())
        + list(pred_vcreg.parameters())
        + list(idm_vcreg.parameters()),
        lr=3e-2,
    )

    for _ in range(420):
        opt_g.zero_grad()
        zg0, zg1 = proj_gram(z_t), proj_gram(z_next)
        lg_pred = torch.nn.functional.mse_loss(
            pred_gram(torch.cat([zg0, act], dim=-1)), zg1
        )
        lg_idm = torch.nn.functional.mse_loss(
            idm_gram(torch.cat([zg0, zg1 - zg0], dim=-1)), act
        )
        lg_reg = gram_loss(zg0, act, zg1)
        (lg_pred + lg_idm + 1.5 * lg_reg).backward()
        opt_g.step()

        opt_v.zero_grad()
        zv0, zv1 = proj_vcreg(z_t), proj_vcreg(z_next)
        lv_pred = torch.nn.functional.mse_loss(
            pred_vcreg(torch.cat([zv0, act], dim=-1)), zv1
        )
        lv_idm = torch.nn.functional.mse_loss(
            idm_vcreg(torch.cat([zv0, zv1 - zv0], dim=-1)), act
        )
        lv_reg = vc_loss(zv0)
        (lv_pred + lv_idm + 0.05 * lv_reg).backward()
        opt_v.step()

    with torch.no_grad():
        zg_final = proj_gram(z_t)
        zv_final = proj_vcreg(z_t)
        _, _, diag_g = infer_controllable_subspace(zg_final, act, proj_gram(z_next))
        _, _, diag_v = infer_controllable_subspace(zv_final, act, proj_vcreg(z_next))

        w_probe = torch.linalg.lstsq(zg_final, s_true).solution
        s_hat = zg_final @ w_probe
        r2_ctrl = (
            1.0
            - (s_true - s_hat).square().sum() / (s_true - s_true.mean(0)).square().sum()
        )

    assert diag_g["controllable_rank"] == 2
    assert float(r2_ctrl.item()) > 0.96
    assert diag_g["nullspace_variance_ratio"] < 0.08
    assert diag_v["nullspace_variance_ratio"] > 0.60


def test_bfloat16_small_batch_and_temporal_variance_fraction():
    """Loss produces finite gradients when B < D in bfloat16; temporal_variance_fraction handles edge cases."""
    torch.manual_seed(7)
    z_t = torch.randn(16, 48, dtype=torch.bfloat16, requires_grad=True)
    act = torch.randn(16, 4, dtype=torch.bfloat16)
    z_next = (0.9 * z_t + 0.3 * torch.nn.functional.pad(act, (0, 44))).detach().clone()
    z_next.requires_grad_(True)

    loss_fn = ControllabilityGramRegLoss(
        horizon=4, num_permutations=0, nullspace_weight=0.0, gather_distributed=False
    )
    loss = loss_fn(z_t, act, z_next)
    assert loss.dtype == torch.bfloat16
    loss.backward()
    assert z_t.grad is not None and torch.isfinite(z_t.grad).all()

    static_seq = torch.randn(12, 1, 8).expand(12, 6, 8).clone()
    moving_seq = torch.cumsum(torch.randn(12, 6, 8), dim=1)
    assert temporal_variance_fraction(static_seq) == pytest.approx(0.0, abs=1e-7)
    assert temporal_variance_fraction(moving_seq) > 0.25
    assert temporal_variance_fraction(moving_seq[0]) > 0.10
    assert temporal_variance_fraction(torch.randn(4, 1, 8)) == 0.0
    assert temporal_variance_fraction(torch.zeros(4, 5, 8)) == 0.0
    with pytest.raises(ValueError, match="Expected 3D"):
        temporal_variance_fraction(torch.zeros(8))


def test_controllability_rank_callback_logs_and_handles_edge_cases(tmp_path):
    """ControllabilityRank integrates with Lightning Trainer + OnlineQueue and handles misaligned/short snapshots."""
    assert _flatten_shape(12) == 12
    assert _flatten_shape((12,)) == 12
    assert _flatten_shape((3, 4)) == 12

    z_t, act, z_next, _ = _make_mixed_control_and_distractor_transitions(n_samples=160)

    class _ToyWorldModel(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.callbacks_modules = torch.nn.ModuleDict()
            self.enc = torch.nn.Identity()
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def training_step(self, batch, batch_idx):
            zt, a, zn = batch
            return {
                "loss": (zt.mean() * 0.0) + self.dummy.square().sum(),
                "z_t": self.enc(zt),
                "action": a,
                "z_next": self.enc(zn),
            }

        def validation_step(self, batch, batch_idx):
            return {"loss": torch.tensor(0.0)}

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=1e-3)

    assert spt.ControllabilityRank is ControllabilityRank

    ds = TensorDataset(z_t, act, z_next)
    train_loader = DataLoader(ds, batch_size=32, shuffle=False)
    val_loader = DataLoader(ds, batch_size=32, shuffle=False)

    cb = ControllabilityRank(
        name="val/ctrl_rank",
        target="z_t",
        action="action",
        next_target="z_next",
        queue_length=160,
        target_shape=(3, 4),
        action_shape=(2,),
        horizon=5,
        verbose=True,
    )
    assert cb.state_key == "ControllabilityRank[name=val/ctrl_rank]"

    cb_quiet = ControllabilityRank(
        name="val/ctrl_rank_quiet",
        target="z_t",
        action="action",
        next_target="z_next",
        queue_length=160,
        target_shape=12,
        action_shape=2,
        horizon=5,
        verbose=False,
    )
    model = _ToyWorldModel()
    trainer = pl.Trainer(
        default_root_dir=str(tmp_path),
        max_epochs=1,
        accelerator="cpu",
        devices=1,
        callbacks=[ModuleRegistryCallback(), cb, cb_quiet],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)
    assert float(trainer.callback_metrics["val/ctrl_rank"].item()) == 2.0
    assert float(trainer.callback_metrics["val/ctrl_rank_quiet"].item()) == 2.0
    assert "val/ctrl_rank_quiet/effective_rank" not in trainer.callback_metrics
    for sub_key in (
        "val/ctrl_rank/effective_rank",
        "val/ctrl_rank/nullspace_variance_ratio",
        "val/ctrl_rank/dynamics_r2",
        "val/ctrl_rank/action_excitation_ratio",
        "val/ctrl_rank/temporal_variance_fraction",
    ):
        assert sub_key in trainer.callback_metrics
        assert torch.isfinite(trainer.callback_metrics[sub_key])

    # Exercise warning guards cleanly without crashing: missing data, mismatched lengths, short queue
    fake_trainer = SimpleNamespace(global_rank=0)
    cb_guard = ControllabilityRank(
        name="guard",
        target="z_t",
        action="action",
        next_target="z_next",
        queue_length=32,
        target_shape=4,
        action_shape=2,
        verbose=False,
    )
    cb_guard.on_validation_batch_end(fake_trainer, model, {}, {}, batch_idx=0)
    cb_guard._z_queue = SimpleNamespace(data=torch.randn(10, 4))
    cb_guard._a_queue = SimpleNamespace(data=torch.randn(8, 2))
    cb_guard._z_next_queue = SimpleNamespace(data=torch.randn(10, 4))
    cb_guard.on_validation_batch_end(fake_trainer, model, {}, {}, batch_idx=0)
    cb_guard._a_queue = SimpleNamespace(data=torch.randn(4, 2))
    cb_guard._z_queue = SimpleNamespace(data=torch.randn(4, 4))
    cb_guard._z_next_queue = SimpleNamespace(data=torch.randn(4, 4))
    cb_guard.on_validation_batch_end(fake_trainer, model, {}, {}, batch_idx=0)


def test_target_trace_immune_to_clutter_variance_inflation():
    """Target controllable trace stays anchored at d_ctrl * min_var_per_ctrl_dim even under 25x clutter."""
    z_low, act_low, zn_low, _ = _make_mixed_control_and_distractor_transitions(
        n_samples=256, distractor_scale=1.0, seed=31
    )
    z_high, act_high, zn_high, _ = _make_mixed_control_and_distractor_transitions(
        n_samples=256, distractor_scale=25.0, seed=31
    )
    loss_fn = ControllabilityGramRegLoss(
        horizon=5, min_var_per_ctrl_dim=0.90, gather_distributed=False
    )
    _, diag_low = loss_fn(z_low, act_low, zn_low, return_diagnostics=True)
    _, diag_high = loss_fn(z_high, act_high, zn_high, return_diagnostics=True)
    assert diag_low["controllable_rank"] == 2
    assert diag_high["controllable_rank"] == 2
    assert diag_high["target_trace"] == pytest.approx(
        diag_low["target_trace"], rel=1e-6
    )
    assert diag_high["target_trace"] == pytest.approx(1.80, rel=1e-6)


def test_preprojector_anchor_recovers_controllable_modes_through_bottleneck():
    """Passing pre-projector (h_t, h_next) recovers exact controllable state through a bottleneck under 15x slow clutter."""
    h_t, act, h_next, q_rot = _make_mixed_control_and_distractor_transitions(
        n_samples=640, distractor_scale=15.0, seed=77
    )
    s_true = (h_t @ q_rot)[:, :2]
    torch.manual_seed(77)
    proj = torch.nn.Linear(12, 4)
    loss_fn = ControllabilityGramRegLoss(
        horizon=5, nullspace_weight=0.90, gather_distributed=False
    )
    opt = torch.optim.AdamW(proj.parameters(), lr=3.5e-2)
    for _ in range(420):
        opt.zero_grad()
        z0 = proj(h_t)
        z1 = proj(h_next)
        loss = loss_fn(z0, act, z1, h_t=h_t, h_next=h_next)
        loss.backward()
        opt.step()

    with torch.no_grad():
        z_raw = proj(h_t)
        z_ctrl = z_raw[:, :2] - z_raw[:, :2].mean(0, keepdim=True)
        s_c = s_true - s_true.mean(0, keepdim=True)
        w_p = torch.linalg.lstsq(z_ctrl, s_c).solution
        s_hat = z_ctrl @ w_p
        r2 = 1.0 - (s_c - s_hat).square().sum() / s_c.square().sum()
        null_energy = (
            (z_raw[:, 2:] - z_raw[:, 2:].mean(0, keepdim=True)).square().mean()
        )
    assert float(r2.item()) > 0.98
    assert float(null_energy.item()) < 0.02


def test_ledoit_wolf_covariance_and_spectral_helpers():
    """_ledoit_wolf_covariance, _effective_rank, and bijection helpers handle degenerate and high-D inputs."""
    gen = torch.Generator().manual_seed(123)
    for n_s, dim in [(32, 64), (128, 16)]:
        x = torch.randn(n_s, dim, generator=gen, dtype=torch.float64)
        xc = x - x.mean(dim=0, keepdim=True)
        s_n = (xc.T @ xc) / float(n_s)
        mu_n = torch.trace(s_n) / float(dim)
        d2_ref = float(
            (
                (s_n - torch.eye(dim, dtype=torch.float64) * mu_n).square().sum()
                / float(dim)
            ).item()
        )
        b2_terms = [
            float(
                (
                    (xc[i : i + 1].T @ xc[i : i + 1] - s_n).square().sum() / float(dim)
                ).item()
            )
            for i in range(n_s)
        ]
        b2_ref = sum(b2_terms) / float(n_s * n_s)
        expected_delta = max(0.05 if n_s <= dim else 1.0e-3, min(1.0, b2_ref / d2_ref))
        _, got_delta = _ledoit_wolf_covariance(x, min_shrinkage=1.0e-3)
        assert float(got_delta.item()) == pytest.approx(
            expected_delta, rel=1e-6, abs=1e-6
        )

    x_iso = torch.randn(32, 64, generator=gen, dtype=torch.float64)
    _, delta_iso = _ledoit_wolf_covariance(x_iso, min_shrinkage=1.0e-3)
    assert float(delta_iso.item()) > 0.65

    _, delta_zero = _ledoit_wolf_covariance(torch.zeros(16, 8, dtype=torch.float64))
    assert float(delta_zero.item()) == 1.0

    assert _effective_rank(torch.randn(1, 6)) == 1.0
    assert _effective_rank(torch.zeros(8, 6)) == 1.0
    assert _deterministic_bijection_indices(32, 0, torch.device("cpu")) == []
    many_perms = _deterministic_bijection_indices(210, 14, torch.device("cpu"))
    assert len(many_perms) == 14
    for idx in many_perms:
        assert torch.equal(torch.sort(idx).values, torch.arange(210, dtype=torch.long))


def test_zero_actions_eval_immutability_and_validation_guards():
    """Zero actions report controllable_rank=0 without collapsing loss; eval never mutates buffers; guards raise ValueError."""
    gen = torch.Generator().manual_seed(55)
    z0 = torch.randn(48, 8, generator=gen, dtype=torch.float32, requires_grad=True)
    z1 = 2.5 * z0.detach() + 0.1 * torch.randn(
        48, 8, generator=gen, dtype=torch.float32
    )
    zero_act = torch.zeros(48, 2, dtype=torch.float32)

    loss_fn = ControllabilityGramRegLoss(horizon=4, gather_distributed=False)
    loss_fn.eval()
    loss, diag = loss_fn(z0, zero_act, z1, return_diagnostics=True)
    assert diag["controllable_rank"] == 0
    assert diag["top_snr_eigenvalue"] == 0.0
    assert torch.isfinite(loss)
    loss.backward()
    assert z0.grad is not None and torch.isfinite(z0.grad).all()

    h0, act, h1, _ = _make_mixed_control_and_distractor_transitions(
        n_samples=48, ambient_dim=8
    )
    assert loss_fn._prev_preproj_basis.numel() == 0
    _, diag_pre = loss_fn(
        z0.detach(), act, z1, h_t=h0, h_next=h1, return_diagnostics=True
    )
    assert loss_fn._prev_preproj_basis.numel() == 0
    assert diag_pre["loss_total"] == pytest.approx(
        diag_pre["loss_cov"]
        + diag_pre["loss_align"]
        + loss_fn.nullspace_weight * diag_pre["loss_nullspace"],
        rel=1e-5,
        abs=1e-6,
    )

    # Fixed controllable_dim in pre-projector mode, default gather_distributed=True, and compute_diagnostics=False
    loss_fixed_pre = ControllabilityGramRegLoss(
        horizon=3, controllable_dim=2, gather_distributed=True
    )
    _ = loss_fixed_pre(z0.detach(), act, z1, h_t=h0, h_next=h1)
    _, _, empty_diag = infer_controllable_subspace(
        h0, act, h1, controllable_dim=2, compute_diagnostics=False
    )
    assert empty_diag == {}

    # Exercise ungathered distributed broadcast path: 1 packed collective in train(), 0 in eval()
    broadcast_calls = []
    orig_is_dist = gramreg_mod.is_dist_avail_and_initialized
    orig_bcast = torch.distributed.broadcast
    try:
        gramreg_mod.is_dist_avail_and_initialized = lambda: True
        torch.distributed.broadcast = lambda tensor, src=0: broadcast_calls.append(
            (tuple(tensor.shape), src)
        )
        loss_ungathered = ControllabilityGramRegLoss(
            horizon=3, gather_distributed=False
        )
        loss_ungathered.eval()
        _ = loss_ungathered(z0.detach(), act, z1, h_t=h0, h_next=h1)
        assert len(broadcast_calls) == 0

        loss_ungathered.train()
        _ = loss_ungathered(z0.detach(), act, z1, h_t=h0, h_next=h1)
        assert len(broadcast_calls) == 1
    finally:
        gramreg_mod.is_dist_avail_and_initialized = orig_is_dist
        torch.distributed.broadcast = orig_bcast
    _, _, zero_diag = infer_controllable_subspace(h0, zero_act, h1)
    assert zero_diag["controllable_rank"] == 0
    assert zero_diag["nullspace_variance_ratio"] == 1.0

    # Validation error branches
    with pytest.raises(ValueError, match="both be provided"):
        loss_fn(z0.detach(), act, z1, h_t=h0, h_next=None)
    with pytest.raises(ValueError, match="matching 2D"):
        loss_fn(z0.detach(), act, z1, h_t=h0.unsqueeze(0), h_next=h1.unsqueeze(0))
    with pytest.raises(ValueError, match="Batch size mismatch"):
        loss_fn(z0[:16].detach(), act[:16], z1[:16], h_t=h0, h_next=h1)
    with pytest.raises(ValueError, match="2D tensors"):
        infer_controllable_subspace(z0.detach().unsqueeze(0), act, z1)
    with pytest.raises(ValueError, match="Shape mismatch"):
        infer_controllable_subspace(z0.detach(), act[:10], z1)
    with pytest.raises(ValueError, match="horizon must be >= 1"):
        infer_controllable_subspace(z0.detach(), act, z1, horizon=0)
    with pytest.raises(ValueError, match="at least 4"):
        infer_controllable_subspace(z0[:3].detach(), act[:3], z1[:3])
    with pytest.raises(ValueError, match="num_permutations"):
        infer_controllable_subspace(z0.detach(), act, z1, num_permutations=-1)
    with pytest.raises(ValueError, match="controllable_dim"):
        infer_controllable_subspace(z0.detach(), act, z1, controllable_dim=0)

    for bad_kwargs in (
        {"horizon": 0},
        {"temper_alpha": -0.1},
        {"nullspace_weight": -0.1},
        {"mp_safety": 0.0},
        {"controllable_dim": 0},
        {"min_var_per_ctrl_dim": 0.0},
        {"ridge": 0.0},
        {"min_shrinkage": 1.5},
        {"num_permutations": -1},
    ):
        with pytest.raises(ValueError):
            ControllabilityGramRegLoss(**bad_kwargs)
