"""Unit tests for PyTorch-level loss optimizations (SSLEY, MEC, CAPI)."""

from contextlib import nullcontext
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from stable_pretraining.methods.capi.loss import positionwise_sinkhorn
from stable_pretraining.methods.mec.loss import MECLoss, _safe_normalize
from stable_pretraining.methods.ssley.loss import SSLEYLoss

DEVICES = (
    ["cpu"]
    + (["cuda"] if torch.cuda.is_available() else [])
    + (["mps"] if torch.backends.mps.is_available() else [])
)

AUTOCAST_CASES = [
    (device, autocast_dtype)
    for device in DEVICES
    for autocast_dtype in (
        (None, torch.bfloat16, torch.float16)
        if device == "cuda"
        else (None, torch.bfloat16)
    )
]


def _autocast(device: str, dtype: torch.dtype | None):
    if dtype is None:
        return nullcontext()
    return torch.autocast(device_type=device, dtype=dtype, enabled=True)


def _ref_ssley(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    n = x.shape[0]
    x = x - x.mean(dim=0)
    y = y - y.mean(dim=0)
    cross_cov = 2 * (x.T @ y) / (n - 1)
    cov = (x.T @ x) / (n - 1) + (y.T @ y) / (n - 1)
    return -2 * torch.trace(cross_cov) + torch.trace(cov @ cov)


def _ref_mec(
    online_pred: torch.Tensor,
    target_proj: torch.Tensor,
    *,
    eps: float = 64.0,
    order: int = 4,
    symmetric: bool = False,
    lambda_inv_scale: float = 1.0,
) -> torch.Tensor:
    batch_size, dim = online_pred.shape
    p = _safe_normalize(online_pred)
    z = _safe_normalize(target_proj)
    lambda_inv = (batch_size * eps / dim) * lambda_inv_scale
    c = p @ z.T
    if symmetric:
        c = (c + c.T) / 2
    c = c / lambda_inv
    power = c
    series = c
    for k in range(2, order + 1):
        power = power @ c
        series = series + ((-1) ** (k + 1) / k) * power
    return -lambda_inv * torch.trace(series) / batch_size


@torch.no_grad()
def _ref_positionwise_sinkhorn(
    logits: torch.Tensor, iterations: int = 3, eps: float = 1e-8
) -> torch.Tensor:
    values = logits.detach().float().transpose(0, 1)
    shift = values.amax(dim=1, keepdim=True)
    q = (values - shift + 50).exp()
    for _ in range(iterations):
        q = q / (q.sum(dim=1, keepdim=True) + eps)
        q = q / (q.sum(dim=-1, keepdim=True) + eps)
    return q.transpose(0, 1).contiguous()


@pytest.mark.unit
@pytest.mark.parametrize(("device", "autocast_dtype"), AUTOCAST_CASES)
@pytest.mark.parametrize("shape", [(8, 64), (32, 16)])
def test_ssley_matches_reference_value_and_grad(device, autocast_dtype, shape):
    torch.manual_seed(10)
    x = torch.randn(*shape, device=device, requires_grad=True)
    y = torch.randn(*shape, device=device, requires_grad=True)
    x_ref = x.detach().cpu().double().requires_grad_(True)
    y_ref = y.detach().cpu().double().requires_grad_(True)

    loss_fn = SSLEYLoss(force_float32=True)
    with _autocast(device, autocast_dtype):
        loss = loss_fn(x, y)
    gx, gy = torch.autograd.grad(loss, (x, y))

    ref = _ref_ssley(x_ref, y_ref)
    grx, gry = torch.autograd.grad(ref, (x_ref, y_ref))

    torch.testing.assert_close(loss.cpu().double(), ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gx.cpu().double(), grx, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gy.cpu().double(), gry, rtol=1e-5, atol=1e-5)


@pytest.mark.unit
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(8, 64), (32, 16)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
def test_ssley_dtype_promotion_and_precision(device, shape, dtype):
    if device == "mps" and dtype == torch.float64:
        pytest.skip("MPS does not support float64")
    torch.manual_seed(15)
    x = torch.randn(*shape, device=device, dtype=dtype, requires_grad=True)
    y = torch.randn(*shape, device=device, dtype=dtype, requires_grad=True)
    x_ref = x.detach().cpu().double().requires_grad_(True)
    y_ref = y.detach().cpu().double().requires_grad_(True)

    loss = SSLEYLoss(force_float32=True)(x, y)
    expected_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    assert loss.dtype == expected_dtype

    ref = _ref_ssley(x_ref, y_ref)
    tol = 1e-12 if dtype == torch.float64 else 1e-5
    torch.testing.assert_close(loss.cpu().double(), ref, rtol=tol, atol=tol)


@pytest.mark.unit
@pytest.mark.parametrize(("device", "autocast_dtype"), AUTOCAST_CASES)
@pytest.mark.parametrize("order", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("symmetric", [False, True])
@pytest.mark.parametrize("shape", [(16, 32), (32, 12)])
def test_mec_matches_reference_value_and_grad(
    device, autocast_dtype, order, symmetric, shape
):
    torch.manual_seed(11)
    p = torch.randn(*shape, device=device, requires_grad=True)
    z = torch.randn(*shape, device=device, requires_grad=True)
    p_ref = p.detach().cpu().double().requires_grad_(True)
    z_ref = z.detach().cpu().double().requires_grad_(True)

    loss_fn = MECLoss(eps=64.0, order=order, symmetric=symmetric)
    with _autocast(device, autocast_dtype):
        loss = loss_fn(p, z)
    gp, gz = torch.autograd.grad(loss, (p, z))

    ref = _ref_mec(p_ref, z_ref, eps=64.0, order=order, symmetric=symmetric)
    grp, grz = torch.autograd.grad(ref, (p_ref, z_ref))

    torch.testing.assert_close(loss.cpu().double(), ref, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(gp.cpu().double(), grp, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(gz.cpu().double(), grz, rtol=1e-4, atol=1e-5)


@pytest.mark.unit
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(16, 32), (32, 12)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
def test_mec_dtype_promotion_and_precision(device, shape, dtype):
    if device == "mps" and dtype == torch.float64:
        pytest.skip("MPS does not support float64")
    torch.manual_seed(16)
    p = torch.randn(*shape, device=device, dtype=dtype, requires_grad=True)
    z = torch.randn(*shape, device=device, dtype=dtype)
    p_ref = p.detach().cpu().double().requires_grad_(True)
    z_ref = z.detach().cpu().double()

    loss = MECLoss(eps=64.0, order=4, symmetric=False)(p, z)
    expected_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    assert loss.dtype == expected_dtype

    ref = _ref_mec(p_ref, z_ref, eps=64.0, order=4, symmetric=False)
    tol = 1e-12 if dtype == torch.float64 else 1e-4
    torch.testing.assert_close(loss.cpu().double(), ref, rtol=tol, atol=tol)


@pytest.mark.unit
@pytest.mark.parametrize(("device", "autocast_dtype"), AUTOCAST_CASES)
@pytest.mark.parametrize("shape", [(1, 1, 1), (8, 6, 32), (4, 1, 16), (1, 5, 8)])
def test_positionwise_sinkhorn_matches_reference(device, autocast_dtype, shape):
    torch.manual_seed(12)
    logits = torch.randn(*shape, device=device) * 0.5
    snapshot = logits.clone()
    with _autocast(device, autocast_dtype):
        out = positionwise_sinkhorn(logits, iterations=3)
    ref = _ref_positionwise_sinkhorn(logits, iterations=3)

    assert out.dtype == torch.float32
    assert out.is_contiguous()
    assert torch.equal(logits, snapshot)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-6)


@pytest.mark.unit
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("iterations", [1, 5])
def test_positionwise_sinkhorn_large_logits_and_iterations(device, iterations):
    torch.manual_seed(17)
    logits = torch.randn(8, 6, 32, device=device) * 20.0 + 1000.0
    out = positionwise_sinkhorn(logits, iterations=iterations)
    ref = _ref_positionwise_sinkhorn(logits, iterations=iterations)

    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-6)


@pytest.mark.unit
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_positionwise_sinkhorn_non_contiguous_and_half_inputs(device, dtype):
    torch.manual_seed(13)
    base = torch.randn(6, 8, 16, device=device, dtype=dtype)
    logits = base.transpose(0, 1)
    snapshot = logits.clone()
    out = positionwise_sinkhorn(logits, iterations=3)
    ref = _ref_positionwise_sinkhorn(logits, iterations=3)

    assert out.dtype == torch.float32
    assert out.is_contiguous()
    assert torch.equal(logits, snapshot)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-6)


@pytest.mark.unit
@pytest.mark.parametrize("device", DEVICES)
def test_positionwise_sinkhorn_many_iterations_and_shifted_row(device):
    torch.manual_seed(18)
    shifted = torch.randn(8, 1, 32, device=device)
    shifted[3] -= 300
    out_shifted = positionwise_sinkhorn(shifted, iterations=5)
    ref_shifted = _ref_positionwise_sinkhorn(shifted, iterations=5)
    assert torch.isfinite(out_shifted).all()
    torch.testing.assert_close(out_shifted, ref_shifted, rtol=1e-6, atol=1e-7)

    many = torch.randn(32, 4, 4096, device=device)
    out_many = positionwise_sinkhorn(many, iterations=20)
    ref_many = _ref_positionwise_sinkhorn(many, iterations=20)
    assert torch.isfinite(out_many).all()
    torch.testing.assert_close(out_many, ref_many, rtol=1e-6, atol=1e-7)


def _check_positionwise_sinkhorn_ddp(
    rank: int, rendezvous: str, use_autocast: bool
) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(14)
    full_logits = torch.randn(10, 4, 16) * 0.5
    expected = _ref_positionwise_sinkhorn(full_logits, iterations=3)
    local_logits = full_logits[:4] if rank == 0 else full_logits[4:]
    snapshot = local_logits.clone()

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
            out = positionwise_sinkhorn(local_logits, iterations=3)
        assert out.dtype == torch.float32
        assert out.is_contiguous()
        assert torch.equal(local_logits, snapshot)
        expected_slice = expected[:4] if rank == 0 else expected[4:]
        torch.testing.assert_close(out, expected_slice, rtol=1e-5, atol=1e-6)
    finally:
        dist.destroy_process_group()


@pytest.mark.unit
@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo unavailable")
@pytest.mark.parametrize("use_autocast", [False, True])
def test_positionwise_sinkhorn_ddp_matches_single_process(tmp_path, use_autocast):
    torch.multiprocessing.spawn(
        _check_positionwise_sinkhorn_ddp,
        args=((tmp_path / f"gloo_capi_{use_autocast}").as_uri(), use_autocast),
        nprocs=2,
    )
