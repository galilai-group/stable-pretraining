"""Unit tests for LossyMultimodalJEPALoss."""

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from stable_pretraining.losses import LossyMultimodalJEPALoss


def _r2_linear_probe(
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
        (y_te.double() - y_te.double().mean(dim=0, keepdim=True))
        .square()
        .sum()
        .clamp_min(1e-8)
    )
    return float((1.0 - ss_res / ss_tot).item())


@pytest.mark.unit
class TestLossyMultimodalJEPALoss:
    """Unit and property tests for LossyMultimodalJEPALoss."""

    def test_exact_zero_dead_sensor_and_nan_gradient_leakage(self):
        """Dead rows (gate == 0) poisoned with NaN/Inf must yield exact 0 gradient and 0 output shift."""
        torch.manual_seed(11)
        loss_fn = LossyMultimodalJEPALoss(shared_dim=4)
        z_a1 = torch.randn(16, 10, requires_grad=True)
        z_b = torch.randn(16, 9, requires_grad=True)
        gate_a = (torch.arange(16) >= 6).float()

        loss1, sh1, pa1, pb1 = loss_fn(z_a1, z_b, gate_a=gate_a, return_latents=True)
        loss1.backward()
        assert torch.isfinite(loss1)
        assert z_a1.grad is not None
        assert float(z_a1.grad[:6].abs().max().item()) == 0.0
        assert float(pa1[:6].abs().max().item()) == 0.0

        z_a2_data = z_a1.detach().clone()
        z_a2_data[:3] = float("nan")
        z_a2_data[3:6] = 1.0e12
        z_a2 = z_a2_data.requires_grad_(True)
        loss2, sh2, pa2, pb2 = loss_fn(
            z_a2, z_b.detach(), gate_a=gate_a, return_latents=True
        )
        loss2.backward()
        assert torch.allclose(loss1.detach(), loss2.detach(), atol=1e-6, rtol=0)
        assert torch.allclose(sh1.detach(), sh2.detach(), atol=1e-6, rtol=0)
        assert torch.allclose(pb1.detach(), pb2.detach(), atol=1e-6, rtol=0)
        assert z_a2.grad is not None and torch.isfinite(z_a2.grad).all()
        assert float(z_a2.grad[:6].abs().max().item()) == 0.0

        # Total dual-sensor blackout (all gates == 0 with NaN inputs) must yield finite loss and exact 0 gradients.
        z_a_dead = torch.full((8, 10), float("nan"), requires_grad=True)
        z_b_dead = torch.full((8, 9), float("nan"), requires_grad=True)
        g_zero = torch.zeros(8)
        loss_dead = loss_fn(z_a_dead, z_b_dead, gate_a=g_zero, gate_b=g_zero)
        loss_dead.backward()
        assert torch.isfinite(loss_dead)
        assert (
            z_a_dead.grad is not None and float(z_a_dead.grad.abs().max().item()) == 0.0
        )
        assert (
            z_b_dead.grad is not None and float(z_b_dead.grad.abs().max().item()) == 0.0
        )

    def test_preserves_private_factor_and_strips_curved_leakage(self):
        """Recovers private contact force where symmetric VICReg collapses and strips curved gravity leakage."""
        from stable_pretraining.losses import VICRegLoss

        torch.manual_seed(23)
        n_tr, n_te, d_sh, d_priv = 400, 160, 4, 4
        n = n_tr + n_te
        q = torch.empty(n, d_sh).uniform_(-1.5, 1.5)
        in_c = q[:, 0] < -0.35
        free_air = (~in_c).float()
        f_priv = torch.where(
            in_c.unsqueeze(-1),
            (-0.35 - q[:, :1]).expand(n, d_priv) * 2.5 + 0.8 * torch.randn(n, d_priv),
            0.15 * torch.randn(n, d_priv),
        )
        curved_grav = torch.cos(0.5 * math.pi * q) + 0.65 * (q.square() - 1.0)
        obs_a = torch.cat(
            (q + 0.04 * torch.randn_like(q), torch.randn(n, d_priv)), dim=-1
        )
        obs_b = torch.cat(
            (q + 0.04 * torch.randn_like(q), curved_grav + f_priv), dim=-1
        )

        # 1. Symmetric VICReg collapses unshared private force.
        torch.manual_seed(123)
        sa = nn.Sequential(nn.Linear(8, 48), nn.SiLU(), nn.Linear(48, 8))
        sb = nn.Sequential(nn.Linear(8, 48), nn.SiLU(), nn.Linear(48, 8))
        vic = VICRegLoss()
        opt_s = torch.optim.AdamW([*sa.parameters(), *sb.parameters()], lr=3.5e-3)
        for _ in range(140):
            opt_s.zero_grad()
            vic(sa(obs_a[:n_tr]), sb(obs_b[:n_tr])).backward()
            opt_s.step()

        # 2. LossyMultimodalJEPALoss recovers private force while keeping free-air gravity leakage low.
        torch.manual_seed(123)
        enc_a = nn.Sequential(nn.Linear(8, 48), nn.SiLU(), nn.Linear(48, 8))
        enc_b = nn.Sequential(nn.Linear(8, 48), nn.SiLU(), nn.Linear(48, 8))
        dec_a = nn.Linear(8, 8)
        dec_b = nn.Linear(8, 8)
        loss_fn = LossyMultimodalJEPALoss(
            shared_dim=d_sh, huber_clip=1.8, gather_distributed=False
        )
        opt = torch.optim.AdamW(
            [
                *enc_a.parameters(),
                *enc_b.parameters(),
                *dec_a.parameters(),
                *dec_b.parameters(),
            ],
            lr=3.5e-3,
        )
        for _ in range(150):
            opt.zero_grad()
            loss, z_sh, z_pa, z_pb = loss_fn(
                enc_a(obs_a[:n_tr]),
                enc_b(obs_b[:n_tr]),
                calib_mask_b=free_air[:n_tr],
                return_latents=True,
            )
            rec = F.mse_loss(
                dec_a(torch.cat((z_sh.detach(), z_pa), -1)), obs_a[:n_tr]
            ) + F.mse_loss(dec_b(torch.cat((z_sh.detach(), z_pb), -1)), obs_b[:n_tr])
            (loss + 4.0 * rec).backward()
            opt.step()

        loss_fn.eval()
        with torch.no_grad():
            zb_sym = sb(obs_b)
            _, sh_all, _, pb_all = loss_fn(
                enc_a(obs_a), enc_b(obs_b), calib_mask_b=free_air, return_latents=True
            )

        r2_sym_force = _r2_linear_probe(
            zb_sym[:n_tr, d_sh:], f_priv[:n_tr], zb_sym[n_tr:, d_sh:], f_priv[n_tr:]
        )
        r2_force = _r2_linear_probe(
            pb_all[:n_tr], f_priv[:n_tr], pb_all[n_tr:], f_priv[n_tr:]
        )
        r2_pose = _r2_linear_probe(sh_all[:n_tr], q[:n_tr], sh_all[n_tr:], q[n_tr:])
        air_tr, air_te = ~in_c[:n_tr], ~in_c[n_tr:]
        r2_grav_leak = _r2_linear_probe(
            pb_all[:n_tr][air_tr],
            curved_grav[:n_tr][air_tr],
            pb_all[n_tr:][air_te],
            curved_grav[n_tr:][air_te],
        )
        assert r2_pose > 0.95
        assert r2_force > 0.85
        assert r2_force > r2_sym_force + 0.25
        assert r2_grav_leak < 0.15

    def test_calib_mask_preserves_boundary_coupled_signal(self):
        """Fitting basis subtraction on free-air rows preserves boundary-coupled contact loads."""
        torch.manual_seed(37)
        n = 256
        z = torch.empty(n, 2).uniform_(-1.5, 1.5)
        is_contact = z[:, 0] < -0.4
        free_air = (~is_contact).float()
        f_contact = torch.where(
            is_contact, (-0.4 - z[:, 0]) * 4.0, torch.zeros_like(z[:, 0])
        ).unsqueeze(-1)
        gravity = torch.cos(0.5 * math.pi * z[:, :1])

        z_a = torch.cat((z, torch.randn(n, 2)), dim=-1)
        z_b = torch.cat((z, gravity + f_contact, torch.randn(n, 1)), dim=-1)
        loss_fn = LossyMultimodalJEPALoss(shared_dim=2)

        _, _, _, pb_unmasked = loss_fn(z_a, z_b, return_latents=True)
        _, _, _, pb_calibrated = loss_fn(
            z_a, z_b, calib_mask_b=free_air, return_latents=True
        )

        r2_unmasked = _r2_linear_probe(
            pb_unmasked[:180], f_contact[:180], pb_unmasked[180:], f_contact[180:]
        )
        r2_calib = _r2_linear_probe(
            pb_calibrated[:180], f_contact[:180], pb_calibrated[180:], f_contact[180:]
        )
        assert r2_calib > 0.92
        assert r2_calib > r2_unmasked + 0.25

    def test_high_dimension_d192_does_not_collapse_and_checkpoint_roundtrips(self):
        """O(1) covariance scaling prevents collapse at D = 192, and registered buffers checkpoint cleanly."""
        torch.manual_seed(53)
        b, d_total, d_sh = 256, 192, 64
        x_a = torch.randn(b, 64)
        x_b = torch.randn(b, 64)
        enc_a = nn.Sequential(nn.Linear(64, 256), nn.SiLU(), nn.Linear(256, d_total))
        enc_b = nn.Sequential(nn.Linear(64, 256), nn.SiLU(), nn.Linear(256, d_total))
        loss_fn = LossyMultimodalJEPALoss(shared_dim=d_sh, huber_clip=1.65)
        opt = torch.optim.AdamW([*enc_a.parameters(), *enc_b.parameters()], lr=4e-3)

        for _ in range(55):
            opt.zero_grad()
            loss = loss_fn(enc_a(x_a), enc_b(x_b))
            loss.backward()
            opt.step()

        with torch.no_grad():
            _, z_sh, z_pa, z_pb = loss_fn(enc_a(x_a), enc_b(x_b), return_latents=True)
        assert float(z_sh.std(dim=0).mean().item()) > 0.65
        assert float(z_pa.std(dim=0).mean().item()) > 0.65
        assert float(z_pb.std(dim=0).mean().item()) > 0.65

        # Verify state_dict checkpoint roundtrip preserves _innov_scale buffer exactly.
        state = loss_fn.state_dict()
        assert "_innov_scale" in state
        reloaded = LossyMultimodalJEPALoss(shared_dim=d_sh, huber_clip=1.65)
        reloaded.load_state_dict(state)
        reloaded.eval()
        loss_fn.eval()
        assert torch.allclose(
            loss_fn(enc_a(x_a), enc_b(x_b)),
            reloaded(enc_a(x_a), enc_b(x_b)),
            atol=1e-7,
            rtol=0,
        )

    def test_ddp_all_gather_parity_with_single_process_global_batch(self, monkeypatch):
        """Single fused all_gather produces identical loss, buffer, latents, and gradients to global batch."""
        import stable_pretraining.losses.multimodal as mm_mod

        torch.manual_seed(71)
        za_global = torch.randn(16, 10, requires_grad=True)
        zb_global = torch.randn(16, 10, requires_grad=True)

        single_fn = LossyMultimodalJEPALoss(
            shared_dim=4, huber_clip=1.7, gather_distributed=False
        )
        loss_global, sh_g, pa_g, pb_g = single_fn(
            za_global, zb_global, return_latents=True
        )
        loss_global.backward()

        # Build rank-1's packed tensor input for the single fused all_gather call.
        ones_r1 = torch.ones((8, 1))
        packed_r1 = torch.cat(
            (
                za_global.detach()[8:],
                zb_global.detach()[8:],
                ones_r1,
                ones_r1,
                ones_r1,
                ones_r1,
            ),
            dim=-1,
        )

        za_r0 = za_global.detach()[:8].clone().requires_grad_(True)
        zb_r0 = zb_global.detach()[:8].clone().requires_grad_(True)
        calls = []
        monkeypatch.setattr(
            mm_mod, "all_gather", lambda t: calls.append(1) or [t, packed_r1]
        )
        monkeypatch.setattr(mm_mod, "get_rank", lambda: 0)

        ddp_fn = LossyMultimodalJEPALoss(
            shared_dim=4, huber_clip=1.7, gather_distributed=True
        )
        loss_r0, sh_r0, pa_r0, pb_r0 = ddp_fn(za_r0, zb_r0, return_latents=True)
        loss_r0.backward()

        assert len(calls) == 1
        assert torch.allclose(loss_global.detach(), loss_r0.detach(), atol=1e-6, rtol=0)
        assert torch.allclose(
            single_fn._innov_scale, ddp_fn._innov_scale, atol=1e-6, rtol=0
        )
        assert torch.allclose(sh_g.detach()[:8], sh_r0.detach(), atol=1e-6, rtol=0)
        assert torch.allclose(pa_g.detach()[:8], pa_r0.detach(), atol=1e-6, rtol=0)
        assert torch.allclose(pb_g.detach()[:8], pb_r0.detach(), atol=1e-6, rtol=0)
        assert za_global.grad is not None and za_r0.grad is not None
        assert zb_global.grad is not None and zb_r0.grad is not None
        assert torch.allclose(za_global.grad[:8], za_r0.grad, atol=1e-5, rtol=1e-4)
        assert torch.allclose(zb_global.grad[:8], zb_r0.grad, atol=1e-5, rtol=1e-4)

    def test_invalid_hyperparameters_and_shapes_raise_value_error(self):
        """Invalid constructor arguments and degenerate forward shapes raise ValueError."""
        with pytest.raises(ValueError, match="shared_dim"):
            LossyMultimodalJEPALoss(shared_dim=0)
        with pytest.raises(ValueError, match="ridge_lambda"):
            LossyMultimodalJEPALoss(shared_dim=2, ridge_lambda=0.0)
        with pytest.raises(ValueError, match="epsilon"):
            LossyMultimodalJEPALoss(shared_dim=2, epsilon=-1e-4)
        with pytest.raises(ValueError, match="loss coefficients"):
            LossyMultimodalJEPALoss(shared_dim=2, align_coeff=-1.0)
        with pytest.raises(ValueError, match="huber_clip"):
            LossyMultimodalJEPALoss(shared_dim=2, huber_clip=0.0)

        loss_fn = LossyMultimodalJEPALoss(shared_dim=3, gather_distributed=False)
        with pytest.raises(ValueError, match="paired 2D views"):
            loss_fn(torch.randn(6), torch.randn(6))
        with pytest.raises(ValueError, match="exceed shared_dim"):
            loss_fn(torch.randn(4, 3), torch.randn(4, 5))
        with pytest.raises(ValueError, match="at least two samples"):
            loss_fn(torch.randn(1, 5), torch.randn(1, 5))
        # Also exercise calib_mask_a path explicitly for 100% branch coverage.
        loss = loss_fn(
            torch.randn(8, 5),
            torch.randn(8, 5),
            calib_mask_a=torch.ones(8),
            calib_mask_b=torch.ones(8),
        )
        assert torch.isfinite(loss)
