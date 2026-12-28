"""Unit tests verifying numerical parity and edge cases for regularizer optimizations."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from stable_pretraining.losses import BarlowTwinsLoss, SwAVLoss
from stable_pretraining.losses.utils import off_diagonal, sinkhorn_knopp
from stable_pretraining.methods.wmse.forward import _eigen_whiten

DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])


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
@pytest.mark.parametrize("use_autocast", [False, True])
def test_sinkhorn_knopp_matches_reference(device, n_iterations, use_autocast):
    torch.manual_seed(2)
    logits = torch.randn(16, 64, device=device) * 0.5
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_autocast):
        out_opt = sinkhorn_knopp(
            logits, teacher_temp=0.1, num_samples=16, n_iterations=n_iterations
        )
    out_ref = _ref_sinkhorn(
        logits, teacher_temp=0.1, num_samples=16, n_iterations=n_iterations
    )
    assert out_opt.dtype == torch.float32
    torch.testing.assert_close(out_opt, out_ref, rtol=1e-5, atol=1e-6)


@pytest.mark.unit
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_sinkhorn_knopp_does_not_mutate_input(device, dtype):
    torch.manual_seed(2)
    logits = (torch.randn(16, 64, device=device) * 0.5).to(dtype)
    snapshot = logits.clone()
    out = sinkhorn_knopp(logits, teacher_temp=0.1, num_samples=16, n_iterations=3)
    assert torch.equal(logits, snapshot)
    assert out.dtype == torch.float32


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
@pytest.mark.parametrize("n_iterations", [0, 3])
def test_sinkhorn_knopp_empty_input_single_process(device, n_iterations):
    empty = torch.empty(0, 64, device=device)
    out_int = sinkhorn_knopp(
        empty, teacher_temp=0.04, num_samples=0, n_iterations=n_iterations
    )
    out_tensor = sinkhorn_knopp(
        empty,
        teacher_temp=0.04,
        num_samples=torch.tensor(0.0, device=device),
        n_iterations=n_iterations,
    )
    assert out_int.shape == (0, 64)
    assert out_tensor.shape == (0, 64)


def _check_sinkhorn_ddp_empty_rank(
    rank: int, rendezvous: str, n_iterations: int, use_autocast: bool
):
    torch.set_num_threads(1)
    torch.manual_seed(7)
    full_logits = torch.randn(16, 64) * 0.5
    expected = sinkhorn_knopp(
        full_logits, teacher_temp=0.04, num_samples=16, n_iterations=n_iterations
    )

    local_logits = full_logits if rank == 0 else torch.empty(0, 64)
    local_n = torch.tensor(float(local_logits.shape[0]))

    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        with torch.autocast(
            device_type="cpu", dtype=torch.bfloat16, enabled=use_autocast
        ):
            out = sinkhorn_knopp(
                local_logits,
                teacher_temp=0.04,
                num_samples=local_n,
                n_iterations=n_iterations,
            )
        if rank == 0:
            assert out.dtype == torch.float32
            torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-6)
        else:
            assert out.shape == (0, 64)
    finally:
        dist.destroy_process_group()


@pytest.mark.unit
@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo unavailable")
@pytest.mark.parametrize("n_iterations", [0, 3])
@pytest.mark.parametrize("use_autocast", [False, True])
def test_sinkhorn_knopp_ddp_empty_rank(tmp_path, n_iterations, use_autocast):
    torch.multiprocessing.spawn(
        _check_sinkhorn_ddp_empty_rank,
        args=(
            (tmp_path / f"gloo_{n_iterations}_{use_autocast}").as_uri(),
            n_iterations,
            use_autocast,
        ),
        nprocs=2,
    )


@pytest.mark.unit
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("use_autocast", [False, True])
def test_swav_sinkhorn_matches_reference(device, use_autocast):
    torch.manual_seed(4)
    scores = torch.randn(16, 32, device=device) * 0.1
    snapshot = scores.clone()
    loss_fn = SwAVLoss(sinkhorn_iterations=3, epsilon=0.05)
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_autocast):
        out_opt = loss_fn.sinkhorn(scores)
    out_ref = _ref_sinkhorn(scores, teacher_temp=0.05, num_samples=16, n_iterations=3)
    assert out_opt.dtype == torch.float32
    assert torch.equal(scores, snapshot)
    torch.testing.assert_close(out_opt, out_ref, rtol=1e-5, atol=1e-6)
    assert loss_fn.sinkhorn(torch.empty(0, 32, device=device)).shape == (0, 32)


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
