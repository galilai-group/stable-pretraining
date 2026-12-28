"""Unit tests for ControllabilityGramRegLoss."""

import copy
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from torch.nn.parallel import DistributedDataParallel as DDP

from stable_pretraining.losses import ControllabilityGramRegLoss
import stable_pretraining.losses.gramreg as gramreg_mod
from stable_pretraining.losses.gramreg import _ledoit_wolf_covariance

pytestmark = pytest.mark.unit


def _make_transitions(
    n_samples: int = 256,
    obs_dim: int = 12,
    ctrl_dim: int = 2,
    action_dim: int = 2,
    distractor_scale: float = 15.0,
    slow_decay: float = 0.995,
    seed: int = 17,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate rotated controllable linear transitions embedded in clutter."""
    g = torch.Generator().manual_seed(seed)
    s_t = torch.randn(n_samples, ctrl_dim, generator=g, dtype=torch.float64)
    act = torch.randn(n_samples, action_dim, generator=g, dtype=torch.float64)
    a_mat = 0.90 * torch.eye(ctrl_dim, dtype=torch.float64)
    if slow_decay > 0.0:
        a_mat[0, 0] = 1.15
    b_mat = 0.80 * torch.eye(ctrl_dim, action_dim, dtype=torch.float64)
    s_next = (
        s_t @ a_mat.T
        + act @ b_mat.T
        + 0.03 * torch.randn(n_samples, ctrl_dim, generator=g, dtype=torch.float64)
    )

    d_null = obs_dim - ctrl_dim
    d_slow = d_null // 2
    slow_t = distractor_scale * torch.randn(
        n_samples, d_slow, generator=g, dtype=torch.float64
    )
    slow_noise = (0.05 if slow_decay > 0.0 else distractor_scale) * torch.randn(
        n_samples, d_slow, generator=g, dtype=torch.float64
    )
    slow_next = slow_decay * slow_t + slow_noise
    tv_t = distractor_scale * torch.randn(
        n_samples, d_null - d_slow, generator=g, dtype=torch.float64
    )
    tv_next = distractor_scale * torch.randn(
        n_samples, d_null - d_slow, generator=g, dtype=torch.float64
    )

    q_orth = torch.linalg.qr(
        torch.randn(obs_dim, obs_dim, generator=g, dtype=torch.float64)
    )[0]
    h_t = (torch.cat([s_t, slow_t, tv_t], dim=-1) @ q_orth.T).float()
    h_next = (torch.cat([s_next, slow_next, tv_next], dim=-1) @ q_orth.T).float()
    return h_t, act.float(), h_next, s_t.float()


def test_preproj_orthogonal_invariance_and_bottleneck_recovery() -> None:
    """SNR spectrum is O(D_pre)-invariant on (h_t, h_next) and loss recovers controllable state."""
    h_t, act, h_next, s_true = _make_transitions(
        n_samples=512, obs_dim=12, ctrl_dim=2, seed=77
    )
    r_orth = torch.linalg.qr(
        torch.randn(
            12, 12, generator=torch.Generator().manual_seed(99), dtype=torch.float64
        )
    )[0]
    _, _, _, ev_a = gramreg_mod._estimate_preproj_controllable_modes(
        h_t.double(),
        act.double(),
        h_next.double(),
        controllable_dim=2,
        horizon=5,
        ridge=1e-3,
    )
    _, _, _, ev_b = gramreg_mod._estimate_preproj_controllable_modes(
        h_t.double() @ r_orth.T,
        act.double(),
        h_next.double() @ r_orth.T,
        controllable_dim=2,
        horizon=5,
        ridge=1e-3,
    )
    torch.testing.assert_close(ev_a, ev_b, atol=1e-8, rtol=1e-8)

    torch.manual_seed(77)
    proj = nn.Linear(12, 4)
    loss_fn = ControllabilityGramRegLoss(
        2, horizon=5, nullspace_weight=0.9, gather_distributed=False
    )
    opt = torch.optim.AdamW(proj.parameters(), lr=3.5e-2)
    for _ in range(380):
        opt.zero_grad()
        loss_fn(proj(h_t), act, proj(h_next), h_t=h_t, h_next=h_next).backward()
        opt.step()

    with torch.no_grad():
        z_out = proj(h_t)
        z_c = z_out[:, :2] - z_out[:, :2].mean(0, keepdim=True)
        s_c = s_true - s_true.mean(0, keepdim=True)
        r2 = (
            1.0
            - (s_c - z_c @ torch.linalg.lstsq(z_c, s_c).solution).square().sum()
            / s_c.square().sum()
        )
        null_var = (z_out[:, 2:] - z_out[:, 2:].mean(0, keepdim=True)).square().mean()
    assert float(r2.item()) > 0.97 and float(null_var.item()) < 0.02


def test_d192_joint_training_prevents_collapse() -> None:
    """Loss stays O(1) at full collapse at D=192 and prevents joint encoder-predictor collapse."""
    h_t, act, h_next, s_all = _make_transitions(
        n_samples=1152,
        obs_dim=192,
        ctrl_dim=4,
        action_dim=4,
        distractor_scale=3.0,
        slow_decay=0.0,
        seed=2026,
    )
    z_zero = torch.zeros(64, 192, requires_grad=True)
    c_loss = ControllabilityGramRegLoss(4, gather_distributed=False)(
        z_zero, act[:64], z_zero, h_t[:64], h_next[:64]
    )
    c_loss.backward()
    assert (
        float(c_loss.item()) > 2.0
        and z_zero.grad is not None
        and float(z_zero.grad.norm().item()) > 0.1
    )

    x_tr, u_tr, xn_tr, s_tr, x_va, s_va = (
        h_t[:1024],
        act[:1024],
        h_next[:1024],
        s_all[:1024],
        h_t[1024:],
        s_all[1024:],
    )

    def _run(use_reg: bool) -> tuple[float, float]:
        torch.manual_seed(11)
        enc, pred = nn.Linear(192, 192, bias=False), nn.Linear(196, 192, bias=False)
        reg = ControllabilityGramRegLoss(
            4, horizon=5, nullspace_weight=1.0, gather_distributed=False
        )
        opt = torch.optim.AdamW(
            list(enc.parameters()) + list(pred.parameters()),
            lr=2.5e-2,
            weight_decay=5.0e-2,
        )
        for _ in range(240):
            opt.zero_grad()
            z0, z1 = enc(x_tr), enc(xn_tr)
            loss = F.mse_loss(pred(torch.cat([z0, u_tr], dim=-1)), z1)
            if use_reg:
                loss = loss + 0.5 * reg(z0, u_tr, z1, x_tr, xn_tr)
            loss.backward()
            opt.step()
        with torch.no_grad():
            z_tr, z_va = enc(x_tr), enc(x_va)
            rms = float((z_va - z_va.mean(0)).square().sum(-1).mean().sqrt().item())
            r2 = float(
                r2_score(
                    s_va.numpy(),
                    Ridge(alpha=1.0)
                    .fit(z_tr.numpy(), s_tr.numpy())
                    .predict(z_va.numpy()),
                )
            )
        return rms, r2

    rms_unreg, r2_unreg = _run(False)
    rms_gram, r2_gram = _run(True)
    assert rms_unreg < 0.05 and r2_unreg < 0.30 and rms_gram > 1.20 and r2_gram > 0.95


def test_checkpoint_resume_no_item_syncs_and_validation_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """State dict preserves pre-projector basis across resume; forward avoids .item() syncs and global TF32 mutations."""
    h_t, act, h_next, _ = _make_transitions(
        n_samples=192, obs_dim=12, ctrl_dim=2, seed=91
    )
    z0, z1 = h_t[:, :4].clone(), h_next[:, :4].clone()
    loss_ref = ControllabilityGramRegLoss(2, horizon=4, gather_distributed=False)
    for sl in (slice(0, 64), slice(64, 128)):
        _ = loss_ref(z0[sl], act[sl], z1[sl], h_t[sl], h_next[sl])

    ckpt = copy.deepcopy(loss_ref.state_dict())
    loss_res = ControllabilityGramRegLoss(2, horizon=4, gather_distributed=False)
    loss_res.load_state_dict(ckpt, strict=True)
    loss_res.load_state_dict(ckpt, strict=True)
    loss_res.load_state_dict({}, strict=False)

    za, zb = (
        z0[128:].clone().requires_grad_(True),
        z0[128:].clone().requires_grad_(True),
    )
    out_ref = loss_ref(za, act[128:], z1[128:], -h_t[128:], -h_next[128:])
    out_res = loss_res(zb, act[128:], z1[128:], -h_t[128:], -h_next[128:])
    out_ref.backward()
    out_res.backward()
    torch.testing.assert_close(out_res, out_ref, rtol=0, atol=0)
    torch.testing.assert_close(zb.grad, za.grad, rtol=0, atol=0)

    prev_prec = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("medium")
        monkeypatch.setattr(
            torch.Tensor,
            "item",
            lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("sync")),
        )
        bf_loss = ControllabilityGramRegLoss(
            2, nullspace_weight=0.0, gather_distributed=False
        ).eval()
        zb_bf = torch.randn(16, 2, dtype=torch.bfloat16, requires_grad=True)
        hb_bf, ab_bf = (
            torch.randn(16, 32, dtype=torch.bfloat16),
            torch.randn(16, 2, dtype=torch.bfloat16),
        )
        val_bf = bf_loss(zb_bf, ab_bf, zb_bf.detach(), hb_bf, 1.5 * hb_bf)
        val_bf.backward()
        assert (
            val_bf.dtype == torch.bfloat16 and bf_loss._prev_preproj_basis.numel() == 0
        )
        assert torch.get_float32_matmul_precision() == "medium"
    finally:
        torch.set_float32_matmul_precision(prev_prec)

    assert torch.isfinite(
        _ledoit_wolf_covariance(torch.randn(16, 32, dtype=torch.float64))
    ).all()
    assert torch.isfinite(
        _ledoit_wolf_covariance(torch.zeros(16, 8, dtype=torch.float64))
    ).all()

    bcast: list[tuple[int, ...]] = []
    monkeypatch.setattr(gramreg_mod, "all_gather", lambda x: [x, x])
    _ = ControllabilityGramRegLoss(2, gather_distributed=True)(
        z0[:32], act[:32], z1[:32], h_t[:32], h_next[:32]
    )
    monkeypatch.setattr(gramreg_mod, "is_dist_avail_and_initialized", lambda: True)
    monkeypatch.setattr(
        torch.distributed, "broadcast", lambda t, src=0: bcast.append(tuple(t.shape))
    )
    _ = ControllabilityGramRegLoss(2, gather_distributed=False)(
        z0[:32], act[:32], z1[:32], h_t[:32], h_next[:32]
    )
    assert bcast == [(26,)]

    for bad in (
        {"controllable_dim": 0},
        {"controllable_dim": True},
        {"controllable_dim": 2, "horizon": 0},
        {"controllable_dim": 2, "temper_alpha": -0.1},
        {"controllable_dim": 2, "nullspace_weight": -0.1},
        {"controllable_dim": 2, "min_var_per_ctrl_dim": 0.0},
        {"controllable_dim": 2, "ridge": 0.0},
        {"controllable_dim": 2, "min_shrinkage": 1.5},
    ):
        with pytest.raises(ValueError):
            ControllabilityGramRegLoss(**bad)  # type: ignore[arg-type]

    g_fn = ControllabilityGramRegLoss(4, gather_distributed=False)
    with pytest.raises(ValueError, match="2D tensors"):
        g_fn(z0.unsqueeze(0), act, z1, h_t, h_next)
    with pytest.raises(ValueError, match="Shape mismatch"):
        g_fn(z0[:16], act, z1[:16], h_t, h_next)
    with pytest.raises(ValueError, match="Require N >= 4"):
        g_fn(z0[:3], act[:3], z1[:3], h_t[:3], h_next[:3])
    with pytest.raises(ValueError, match="controllable_dim=6"):
        ControllabilityGramRegLoss(6, gather_distributed=False)(
            z0, act, z1, h_t, h_next
        )


def _ddp_worker(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    h_full, act_full, hn_full, _ = _make_transitions(
        n_samples=128, obs_dim=12, ctrl_dim=2, seed=515
    )
    torch.manual_seed(808)
    ref_enc = nn.Linear(12, 6, bias=False)
    ControllabilityGramRegLoss(2, horizon=4, gather_distributed=False)(
        ref_enc(h_full), act_full, ref_enc(hn_full), h_full, hn_full
    ).backward()
    exp_grad = ref_enc.weight.grad.detach().clone()

    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=45),
    )
    try:
        sl = slice(0, 64) if rank == 0 else slice(64, 128)
        torch.manual_seed(808)
        loc_enc = DDP(nn.Linear(12, 6, bias=False))
        ControllabilityGramRegLoss(2, horizon=4, gather_distributed=True)(
            loc_enc(h_full[sl]),
            act_full[sl],
            loc_enc(hn_full[sl]),
            h_full[sl],
            hn_full[sl],
        ).backward()
        torch.testing.assert_close(
            loc_enc.module.weight.grad, exp_grad, atol=1e-5, rtol=1e-5
        )

        local_fn = ControllabilityGramRegLoss(2, horizon=4, gather_distributed=False)
        sgn = 1.0 if rank == 0 else -1.0
        _ = local_fn(
            loc_enc.module(h_full[sl]).detach(),
            act_full[sl],
            loc_enc.module(hn_full[sl]).detach(),
            sgn * h_full[sl],
            sgn * hn_full[sl],
        )
        bases = [torch.zeros_like(local_fn._prev_preproj_basis) for _ in range(2)]
        dist.all_gather(bases, local_fn._prev_preproj_basis)
        torch.testing.assert_close(bases[0], bases[1], rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.distributed
def test_two_process_ddp_loss_and_gradient_parity(tmp_path) -> None:
    """Two-process DDP matches single-process global gradients and syncs basis when ungathered."""
    mp.spawn(_ddp_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2)
