"""Unit tests verifying numerical equivalence of regularizer optimizations."""

import pytest
import torch
import torch.nn.functional as F

from stable_pretraining.losses import BarlowTwinsLoss, SwAVLoss, VCRegLoss
from stable_pretraining.losses.utils import off_diagonal, sinkhorn_knopp
from stable_pretraining.methods.wmse import _eigen_whiten

DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])


def _ref_vcreg(
    z: torch.Tensor, std_coeff: float = 25.0, cov_coeff: float = 1.0, eps: float = 1e-4
) -> torch.Tensor:
    z = z - z.mean(dim=0)
    std = torch.sqrt(z.var(dim=0) + eps)
    std_loss = torch.mean(F.relu(1 - std)) / 2
    cov = (z.T @ z) / (z.size(0) - 1)
    cov_loss = off_diagonal(cov).pow(2).sum().div(z.size(1))
    return std_coeff * std_loss + cov_coeff * cov_loss


def _ref_barlow(
    z_i: torch.Tensor, z_j: torch.Tensor, lambd: float = 5e-3
) -> torch.Tensor:
    zi_n = (z_i - z_i.mean(dim=0)) / (z_i.std(dim=0) + 1e-5)
    zj_n = (z_j - z_j.mean(dim=0)) / (z_j.std(dim=0) + 1e-5)
    c = (zi_n.T @ zj_n) / z_i.size(0)
    on_diag = (torch.diagonal(c) - 1).pow(2).sum()
    off_diag = off_diagonal(c).pow(2).sum()
    return on_diag + lambd * off_diag


def _ref_sinkhorn(
    teacher_output: torch.Tensor,
    teacher_temp: float,
    num_samples: int | torch.Tensor,
    n_iterations: int = 3,
) -> torch.Tensor:
    Q = torch.exp(teacher_output.float() / teacher_temp).t()
    K = Q.shape[0]
    Q = Q / torch.sum(Q)
    for _ in range(n_iterations):
        Q = Q / torch.sum(Q, dim=1, keepdim=True) / K
        Q = Q / torch.sum(Q, dim=0, keepdim=True) / num_samples
    return (Q * num_samples).t()


@pytest.mark.unit
@pytest.mark.parametrize("device", DEVICES)
def test_vcreg_matches_reference_value_and_grad(device):
    torch.manual_seed(0)
    z_opt = torch.randn(32, 64, device=device, requires_grad=True)
    z_ref = z_opt.detach().clone().requires_grad_(True)

    loss_opt = VCRegLoss()(z_opt)
    loss_ref = _ref_vcreg(z_ref)
    loss_opt.backward()
    loss_ref.backward()

    torch.testing.assert_close(loss_opt, loss_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(z_opt.grad, z_ref.grad, rtol=1e-5, atol=1e-5)


@pytest.mark.unit
@pytest.mark.parametrize("device", DEVICES)
def test_barlow_twins_matches_reference_value_and_grad(device):
    torch.manual_seed(1)
    zi_opt = torch.randn(32, 64, device=device, requires_grad=True)
    zj_opt = torch.randn(32, 64, device=device, requires_grad=True)
    zi_ref = zi_opt.detach().clone().requires_grad_(True)
    zj_ref = zj_opt.detach().clone().requires_grad_(True)

    loss_opt = BarlowTwinsLoss(lambd=5e-3)(zi_opt, zj_opt)
    loss_ref = _ref_barlow(zi_ref, zj_ref, lambd=5e-3)
    loss_opt.backward()
    loss_ref.backward()

    torch.testing.assert_close(loss_opt, loss_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(zi_opt.grad, zi_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(zj_opt.grad, zj_ref.grad, rtol=1e-5, atol=1e-5)


@pytest.mark.unit
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("n_iterations", [0, 3])
def test_sinkhorn_knopp_matches_reference(device, n_iterations):
    torch.manual_seed(2)
    logits = torch.randn(16, 64, device=device) * 0.5
    out_opt = sinkhorn_knopp(
        logits, teacher_temp=0.1, num_samples=16, n_iterations=n_iterations
    )
    out_ref = _ref_sinkhorn(
        logits, teacher_temp=0.1, num_samples=16, n_iterations=n_iterations
    )
    torch.testing.assert_close(out_opt, out_ref, rtol=1e-5, atol=1e-6)


@pytest.mark.unit
@pytest.mark.parametrize("device", DEVICES)
def test_sinkhorn_knopp_tensor_num_samples_and_large_offset(device):
    torch.manual_seed(3)
    base = torch.randn(16, 64, device=device) * 0.5
    shifted = base + 100.0
    n = torch.tensor(16.0, device=device)
    out_base = sinkhorn_knopp(base, teacher_temp=0.04, num_samples=n, n_iterations=3)
    out_shifted = sinkhorn_knopp(
        shifted, teacher_temp=0.04, num_samples=n, n_iterations=3
    )
    assert torch.isfinite(out_shifted).all()
    torch.testing.assert_close(out_shifted, out_base, rtol=1e-3, atol=1e-4)
    torch.testing.assert_close(
        out_shifted.sum(dim=1), torch.ones(16, device=device), rtol=1e-4, atol=1e-4
    )


@pytest.mark.unit
@pytest.mark.parametrize("device", DEVICES)
def test_swav_sinkhorn_matches_reference(device):
    torch.manual_seed(4)
    scores = torch.randn(16, 32, device=device) * 0.1
    loss_fn = SwAVLoss(sinkhorn_iterations=3, epsilon=0.05)
    out_opt = loss_fn.sinkhorn(scores)
    out_ref = _ref_sinkhorn(scores, teacher_temp=0.05, num_samples=16, n_iterations=3)
    torch.testing.assert_close(out_opt, out_ref, rtol=1e-5, atol=1e-6)


@pytest.mark.unit
def test_wmse_eigen_whiten_mps_matches_cpu():
    torch.manual_seed(5)
    z_cpu = torch.randn(32, 16, requires_grad=True)
    out_cpu = _eigen_whiten(z_cpu, eps=1e-3)
    out_cpu.square().mean().backward()

    if not torch.backends.mps.is_available():
        assert torch.isfinite(out_cpu).all()
        return

    z_mps = z_cpu.detach().to("mps").requires_grad_(True)
    out_mps = _eigen_whiten(z_mps, eps=1e-3)
    out_mps.square().mean().backward()

    torch.testing.assert_close(out_mps.cpu(), out_cpu, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(z_mps.grad.cpu(), z_cpu.grad, rtol=1e-4, atol=1e-4)
