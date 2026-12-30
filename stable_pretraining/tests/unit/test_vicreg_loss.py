"""Numerical and distributed checks for VICReg."""

from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from stable_pretraining.losses import VICRegLoss
from stable_pretraining.methods import VICReg


def _reference(x, y, eps=1e-4):
    """Evaluate the two-view objective directly on one concatenated batch."""

    def regularizer(z):
        std = (z.var(dim=0) + eps).sqrt()
        cov = torch.cov(z.T)
        off = cov[~torch.eye(z.size(1), device=z.device, dtype=torch.bool)]
        return 2.5 * torch.relu(1 - std).mean() + 2 * off.square().sum() / z.size(1)

    return 3 * (x - y).square().mean() + regularizer(x) + regularizer(y)


@pytest.mark.unit
def test_vicreg_fused_cpu_fallback():
    encoder = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
    model = VICReg(encoder, projector_dims=(8,), fused_vicreg=True)
    loss = model.vicreg_loss
    assert loss.fused
    eager = VICRegLoss()
    assert not eager.fused
    eager.load_state_dict(loss.state_dict())
    views = torch.randn(
        2, 8, 16, generator=torch.Generator().manual_seed(42), requires_grad=True
    )
    with pytest.warns(UserWarning, match="not on the same CUDA device") as caught:
        for _ in range(2):
            got, expected = loss(*views), eager(*views)
            torch.testing.assert_close(got, expected, rtol=0, atol=0)
            torch.testing.assert_close(
                torch.autograd.grad(got, views),
                torch.autograd.grad(expected, views),
                rtol=0,
                atol=0,
            )
    assert len(caught) == 1


@pytest.mark.unit
def test_fused_vicreg_compiled_fallback():
    # Capture an unsupported shape without allowing a graph break for warnings.
    fn = torch.compile(VICRegLoss(fused=True), backend="eager", fullgraph=True)
    views = torch.randn(
        2, 8, 16, generator=torch.Generator().manual_seed(42), requires_grad=True
    )
    got, expected = fn(*views), VICRegLoss()(*views)
    torch.testing.assert_close(got, expected)
    torch.testing.assert_close(
        torch.autograd.grad(got, views), torch.autograd.grad(expected, views)
    )


def _require_triton(count=1):
    pytest.importorskip("triton")
    if torch.version.cuda is None or any(
        torch.cuda.get_device_capability(i)[0] < 8 for i in range(count)
    ):
        pytest.skip("Fused VICReg requires NVIDIA Ampere or newer")


def _fused(loss, x, y):
    from stable_pretraining.losses._vicreg_triton import _FusedVCReg

    with patch.object(_FusedVCReg, "apply", wraps=_FusedVCReg.apply) as call:
        with torch.autocast("cuda", dtype=x.dtype, enabled=x.dtype != torch.float32):
            result = loss(x, y)
        call.assert_called_once()
    return result


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_fused_vicreg_loss_and_gradients(dtype):
    _require_triton()
    gen = torch.Generator(device="cuda").manual_seed(42)
    # Non-contiguous inputs, non-default coefficients, both sides of the hinge.
    v = torch.randn(2, 2048, 256, device="cuda", generator=gen, dtype=dtype).transpose(
        1, 2
    )
    v[0] *= 0.5
    v.requires_grad_()
    loss = VICRegLoss(3.0, 5.0, 2.0, epsilon=0.02, fused=True)
    got = _fused(loss, *v)
    ref = _reference(*v.double(), eps=0.02)
    torch.testing.assert_close(got.double(), ref, atol=0, rtol=1e-5)
    (grad,) = torch.autograd.grad(-3 * got, v)
    (expected,) = torch.autograd.grad(-3 * ref, v)
    assert (grad.float() - expected.float()).norm() <= (
        1e-5 if dtype == torch.float32 else 0.008
    ) * expected.float().norm()


@pytest.mark.gpu
def test_fused_vicreg_near_diagonal():
    _require_triton()
    # A Gram subtraction in FP32 rounds this positive penalty down to zero.
    x = torch.zeros(512, 2048, device="cuda")
    x[::2, 0], x[1::2, 0] = 1.0, -1.0
    x[:, 1] = x[:, 0] * 1.0e-4
    x.requires_grad_()
    loss = VICRegLoss(sim_coeff=0.0, std_coeff=0.0, fused=True)
    got = _fused(loss, x, torch.zeros_like(x))
    ref = torch.cov(x[:, :2].double().T)[0, 1].square() * 2 / x.size(1)
    torch.testing.assert_close(got.double(), ref, rtol=1e-5, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(got, x), torch.autograd.grad(ref, x), rtol=1e-5, atol=0
    )


@pytest.mark.gpu
@pytest.mark.parametrize(
    "shape, reason", [((17, 2048), "global batch size"), ((256, 31), "width")]
)
def test_fused_vicreg_unsupported_shape(shape, reason):
    _require_triton()
    x = torch.randn(shape, device="cuda", requires_grad=True)
    y = x.detach().flip(0)
    with pytest.warns(UserWarning, match=reason):
        got = VICRegLoss(fused=True)(x, y)
    ref = VICRegLoss()(x, y)
    torch.testing.assert_close(got, ref)
    torch.testing.assert_close(torch.autograd.grad(got, x), torch.autograd.grad(ref, x))


@pytest.mark.gpu
def test_fused_vicreg_reports_tf32():
    _require_triton()
    x = torch.randn(256, 2048, device="cuda")
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        with pytest.warns(UserWarning, match="TF32 matmul is enabled"):
            VICRegLoss(fused=True)(x, x)
    finally:
        torch.set_float32_matmul_precision(previous)


def _check_vicreg(rank, rendezvous, backend, dtype):
    gpu = backend == "nccl"
    device = torch.device("cpu")
    if gpu:
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
    # Lightning can construct the loss before distributed initialization.
    loss = VICRegLoss(3.0, 5.0, 2.0, fused=gpu)
    n, width = (128, 2048) if gpu else (4, 11)
    gen = torch.Generator().manual_seed(42)
    views = torch.randn(2, 2 * n, 16, generator=gen, dtype=torch.float64)
    views[:, n:] += 1.5
    views[1, :n] *= 0.2
    views = views.to(device=device, dtype=torch.float32 if gpu else torch.float64)
    layer = nn.Linear(16, width, bias=False, device=device, dtype=views.dtype)
    with torch.no_grad():
        layer.weight.copy_(torch.randn(width, 16, generator=gen) / 4)
    shard = slice(rank * n, (rank + 1) * n)
    local = views[:, shard].clone().requires_grad_()
    weight = layer.weight.detach().clone().requires_grad_()
    views.requires_grad_()
    projected = nn.functional.linear(views, weight).to(dtype)
    ref = _reference(*projected.double())
    ref.backward()
    dist.init_process_group(
        backend,
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=120),
    )

    # Run the body in its own function so its DDP model is freed before the
    # process group is destroyed (its destructor can hang the worker at exit).
    def _run() -> None:
        model = DistributedDataParallel(layer, device_ids=[rank] if gpu else None)
        x, y = model(local).to(dtype).unbind()
        got = _fused(loss, x, y) if gpu else loss(x, y)
        got.backward()
        avg = got.detach().clone()
        dist.all_reduce(avg)
        torch.testing.assert_close(avg.double() / 2, ref.detach(), rtol=1e-5, atol=1e-8)
        # DDP averages parameter gradients. Input gradients remain local.
        for actual, expected in (
            (layer.weight.grad, weight.grad),
            (local.grad, 2 * views.grad[:, shard]),
        ):
            tol = 0.008 if dtype == torch.bfloat16 else 1e-5
            assert (actual - expected).norm() <= tol * expected.norm()

    try:
        _run()
    finally:
        dist.destroy_process_group()


@pytest.mark.unit
@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo unavailable")
def test_vicreg_ddp_matches_global_batch(tmp_path):
    torch.multiprocessing.spawn(
        _check_vicreg,
        args=((tmp_path / "gloo").as_uri(), "gloo", torch.float64),
        nprocs=2,
    )


@pytest.mark.ddp
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_vicreg_ddp_matches_global_batch(tmp_path, dtype):
    _require_triton(2)
    if not dist.is_nccl_available():
        pytest.skip("NCCL unavailable")
    torch.multiprocessing.spawn(
        _check_vicreg, args=((tmp_path / "nccl").as_uri(), "nccl", dtype), nprocs=2
    )
