"""Unit tests for MPS Metal kernels (VISReg and Epps-Pulley / SIGReg)."""

import math
import pytest
import torch

from stable_pretraining.losses._mps_kernels import (
    can_use_visreg_mps_kernel,
    epps_pulley_mps,
    mps_kernels_available,
    visreg_shape_loss_mps,
)
from stable_pretraining.methods.lejepa.modules import EppsPulley, SlicedEppsPulley
from stable_pretraining.methods.visreg.loss import VISRegLoss

MPS_AVAILABLE = mps_kernels_available()


@pytest.mark.unit
def test_fused_defaults_to_false_and_cpu_warns_once():
    assert not VISRegLoss().fused
    assert not EppsPulley().fused

    eager = VISRegLoss(num_projections=16)
    fused = VISRegLoss(num_projections=16, fused=True)
    z = torch.randn(2, 16, 8, requires_grad=True)

    with pytest.warns(UserWarning, match="Falling back to PyTorch") as caught:
        torch.manual_seed(0)
        l_fused_1 = fused(z)
        l_fused_2 = fused(z)
    assert len(caught) == 1

    torch.manual_seed(0)
    l_eager_1 = eager(z)
    l_eager_2 = eager(z)
    torch.testing.assert_close(l_fused_1, l_eager_1, atol=0, rtol=0)
    torch.testing.assert_close(l_fused_2, l_eager_2, atol=0, rtol=0)


@pytest.mark.unit
def test_can_use_visreg_mps_kernel_guards():
    cpu_t = torch.randn(2, 16, 8)
    assert not can_use_visreg_mps_kernel(cpu_t)

    if MPS_AVAILABLE:
        assert can_use_visreg_mps_kernel(torch.randn(2, 16, 8, device="mps"))
        assert not can_use_visreg_mps_kernel(
            torch.randn(2, 16, 8, device="mps", dtype=torch.float16)
        )
        assert not can_use_visreg_mps_kernel(torch.randn(1, 1025, 4, device="mps"))


@pytest.mark.unit
@pytest.mark.skipif(not MPS_AVAILABLE, reason="MPS compile_shader unavailable")
@pytest.mark.parametrize("B", [1, 17, 100, 255, 256, 512, 1024])
def test_visreg_mps_kernel_matches_pytorch_exact(B):
    torch.manual_seed(0)
    V, K = 3, 64
    p_ref = torch.randn(V, B, K, device="mps", requires_grad=True)
    p_mtl = p_ref.detach().clone().requires_grad_(True)

    q = torch.linspace(1, B, B, device="mps", dtype=torch.float32) / (B + 1)
    target = torch.erfinv(2 * q - 1).mul_(math.sqrt(2))

    loss_ref = (p_ref.sort(dim=1).values - target.view(1, B, 1)).pow(2).mean()
    loss_ref.backward()

    loss_mtl = visreg_shape_loss_mps(p_mtl, target)
    loss_mtl.backward()

    torch.testing.assert_close(loss_mtl, loss_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(p_mtl.grad, p_ref.grad, rtol=1e-5, atol=1e-5)


@pytest.mark.unit
@pytest.mark.skipif(not MPS_AVAILABLE, reason="MPS compile_shader unavailable")
def test_visreg_loss_fused_mps_matches_eager():
    eager = VISRegLoss(num_projections=64, fused=False).to("mps")
    fused = VISRegLoss(num_projections=64, fused=True).to("mps")

    torch.manual_seed(42)
    z_ref = torch.randn(4, 128, 32, device="mps", requires_grad=True)
    z_mtl = z_ref.detach().clone().requires_grad_(True)

    torch.mps.manual_seed(7)
    loss_ref = eager(z_ref)
    loss_ref.backward()

    torch.mps.manual_seed(7)
    loss_mtl = fused(z_mtl)
    loss_mtl.backward()

    torch.testing.assert_close(loss_mtl, loss_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(z_mtl.grad, z_ref.grad, rtol=1e-5, atol=1e-5)


@pytest.mark.unit
@pytest.mark.skipif(not MPS_AVAILABLE, reason="MPS compile_shader unavailable")
@pytest.mark.parametrize("shape", [(32, 64), (256, 512), (100, 128)])
def test_epps_pulley_mps_kernel_matches_pytorch_exact(shape):
    N, S = shape
    eager = EppsPulley(t_max=3.0, n_points=17, fused=False).to("mps")
    fused = EppsPulley(t_max=3.0, n_points=17, fused=True).to("mps")

    torch.manual_seed(11)
    x_ref = torch.randn(N, S, device="mps", requires_grad=True)
    x_mtl = x_ref.detach().clone().requires_grad_(True)
    x_mod = x_ref.detach().clone().requires_grad_(True)
    upstream = torch.randn(S, device="mps")

    out_ref = eager(x_ref)
    (out_ref * upstream).sum().backward()

    out_mtl = epps_pulley_mps(x_mtl, eager.t, eager.phi, eager.weights)
    (out_mtl * upstream).sum().backward()
    torch.testing.assert_close(out_mtl, out_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x_mtl.grad, x_ref.grad, rtol=1e-5, atol=1e-5)

    out_mod = fused(x_mod)
    (out_mod * upstream).sum().backward()
    torch.testing.assert_close(out_mod, out_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x_mod.grad, x_ref.grad, rtol=1e-5, atol=1e-5)


@pytest.mark.unit
@pytest.mark.skipif(not MPS_AVAILABLE, reason="MPS compile_shader unavailable")
def test_sliced_epps_pulley_fused_mps_matches_eager():
    eager = SlicedEppsPulley(num_slices=128, t_max=3.0, n_points=17, fused=False).to(
        "mps"
    )
    fused = SlicedEppsPulley(num_slices=128, t_max=3.0, n_points=17, fused=True).to(
        "mps"
    )
    torch.manual_seed(13)
    x_ref = torch.randn(64, 32, device="mps", requires_grad=True)
    x_mtl = x_ref.detach().clone().requires_grad_(True)

    loss_ref = eager(x_ref)
    loss_ref.backward()
    loss_mtl = fused(x_mtl)
    loss_mtl.backward()

    torch.testing.assert_close(loss_mtl, loss_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x_mtl.grad, x_ref.grad, rtol=1e-5, atol=1e-5)
