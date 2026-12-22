"""Unit tests for ControllabilityGramRegLoss and ControllabilityRank callback."""

import lightning.pytorch as pl
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

import stable_pretraining as spt
from stable_pretraining.callbacks import ControllabilityRank
from stable_pretraining.callbacks.registry import ModuleRegistryCallback
from stable_pretraining.losses import (
    ControllabilityGramRegLoss,
    VCRegLoss,
    infer_controllable_subspace,
    temporal_variance_fraction,
)
from stable_pretraining.losses.gramreg import _ledoit_wolf_covariance

pytestmark = pytest.mark.unit


def _make_mixed_control_and_distractor_transitions(
    n_samples: int = 256,
    ambient_dim: int = 12,
    distractor_scale: float = 20.0,
    seed: int = 17,
):
    """Build 2D unstable/integrator controllable plant mixed with 10D high-variance clutter."""
    gen = torch.Generator().manual_seed(seed)
    s_ctrl = torch.randn(n_samples, 2, generator=gen, dtype=torch.float64)
    action = torch.randn(n_samples, 2, generator=gen, dtype=torch.float64)
    a_true = torch.tensor([[1.15, 0.20], [0.0, 0.92]], dtype=torch.float64)
    b_true = torch.tensor([[0.80, 0.0], [0.15, 0.75]], dtype=torch.float64)
    noise_ctrl = 0.03 * torch.randn(n_samples, 2, generator=gen, dtype=torch.float64)
    s_ctrl_next = s_ctrl @ a_true.T + action @ b_true.T + noise_ctrl

    # 10D uncontrollable distractor modes (5 persistent slow scenes + 5 Noisy-TV bursts)
    d_null = ambient_dim - 2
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


def test_gramreg_quenches_distractor_nullspace_unlike_isotropic_vcreg():
    """Intent test: linear projector trained with GramReg quenches 20x distractors while keeping R^2 > 0.98."""
    z_t, act, z_next, q_rot = _make_mixed_control_and_distractor_transitions(
        n_samples=320
    )
    # True controllable coordinates prior to rotation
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
        lg_reg, _ = gram_loss(zg0, act, zg1, return_diagnostics=True)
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

        # Linear probe R^2 onto true 2D controllable state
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
    """Loss produces finite gradients when B < D in bfloat16; temporal_variance_fraction flags static shortcuts."""
    torch.manual_seed(7)
    z_t = torch.randn(16, 48, dtype=torch.bfloat16, requires_grad=True)
    act = torch.randn(16, 4, dtype=torch.bfloat16)
    z_next = (0.9 * z_t + 0.3 * torch.nn.functional.pad(act, (0, 44))).detach().clone()
    z_next.requires_grad_(True)

    loss_fn = ControllabilityGramRegLoss(horizon=4, gather_distributed=False)
    loss = loss_fn(z_t, act, z_next)
    assert loss.dtype == torch.bfloat16
    loss.backward()
    assert z_t.grad is not None and torch.isfinite(z_t.grad).all()

    static_seq = torch.randn(12, 1, 8).expand(12, 6, 8).clone()
    moving_seq = torch.cumsum(torch.randn(12, 6, 8), dim=1)
    assert temporal_variance_fraction(static_seq) == pytest.approx(0.0, abs=1e-7)
    assert temporal_variance_fraction(moving_seq) > 0.25


def test_controllability_rank_callback_logs_via_online_queue(tmp_path):
    """ControllabilityRank integrates with Lightning Trainer + OnlineQueue discovery like RankMe."""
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
        target_shape=12,
        action_shape=2,
        horizon=5,
        verbose=True,
    )
    model = _ToyWorldModel()
    trainer = pl.Trainer(
        default_root_dir=str(tmp_path),
        max_epochs=1,
        accelerator="cpu",
        devices=1,
        callbacks=[ModuleRegistryCallback(), cb],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)
    assert float(trainer.callback_metrics["val/ctrl_rank"].item()) == 2.0
    for sub_key in (
        "val/ctrl_rank/effective_rank",
        "val/ctrl_rank/nullspace_variance_ratio",
        "val/ctrl_rank/dynamics_r2",
        "val/ctrl_rank/action_excitation_ratio",
        "val/ctrl_rank/temporal_variance_fraction",
    ):
        assert sub_key in trainer.callback_metrics
        assert torch.isfinite(trainer.callback_metrics[sub_key])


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


def test_ledoit_wolf_covariance_matches_closed_form_shrinkage():
    """_ledoit_wolf_covariance must match exact Ledoit-Wolf (2004) shrinkage intensity for B < D and B > D."""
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
        assert got_delta == pytest.approx(expected_delta, rel=1e-6, abs=1e-6)
    # Isotropic N(0, I) at B=32, D=64 must shrink strongly (> 0.65), never collapsing to the 0.05 floor
    x_iso = torch.randn(32, 64, generator=gen, dtype=torch.float64)
    _, delta_iso = _ledoit_wolf_covariance(x_iso, min_shrinkage=1.0e-3)
    assert delta_iso > 0.65


def test_zero_actions_eval_immutability_and_validation_guards():
    """Zero actions report controllable_rank=0 without collapsing loss; eval never mutates _prev_preproj_basis."""
    gen = torch.Generator().manual_seed(55)
    z0 = torch.randn(48, 8, generator=gen, dtype=torch.float32, requires_grad=True)
    z1 = torch.randn(48, 8, generator=gen, dtype=torch.float32)
    zero_act = torch.zeros(48, 2, dtype=torch.float32)

    loss_fn = ControllabilityGramRegLoss(horizon=4, gather_distributed=False)
    loss_fn.eval()
    loss, diag = loss_fn(z0, zero_act, z1, return_diagnostics=True)
    assert diag["controllable_rank"] == 0
    assert diag["top_snr_eigenvalue"] == 0.0
    assert torch.isfinite(loss)
    loss.backward()
    assert z0.grad is not None and torch.isfinite(z0.grad).all()

    # Eval pass with pre-projector features must not mutate _prev_preproj_basis
    h0, act, h1, _ = _make_mixed_control_and_distractor_transitions(
        n_samples=48, ambient_dim=8
    )
    assert loss_fn._prev_preproj_basis is None
    _, diag_pre = loss_fn(
        z0.detach(), act, z1, h_t=h0, h_next=h1, return_diagnostics=True
    )
    assert loss_fn._prev_preproj_basis is None
    assert diag_pre["loss_total"] == pytest.approx(
        diag_pre["loss_cov"]
        + diag_pre["loss_align"]
        + loss_fn.nullspace_weight * diag_pre["loss_nullspace"],
        rel=1e-5,
        abs=1e-6,
    )

    with pytest.raises(ValueError, match="both be provided"):
        loss_fn(z0.detach(), act, z1, h_t=h0, h_next=None)
    with pytest.raises(ValueError, match="Batch size mismatch"):
        loss_fn(z0[:16].detach(), act[:16], z1[:16], h_t=h0, h_next=h1)
    with pytest.raises(ValueError, match="temper_alpha"):
        ControllabilityGramRegLoss(temper_alpha=-0.1)
