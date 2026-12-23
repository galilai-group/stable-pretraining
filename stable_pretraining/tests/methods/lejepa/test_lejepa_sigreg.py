"""Check LeJEPA's optional fused SIGReg against the PyTorch statistic."""

from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from stable_pretraining.methods.lejepa import EppsPulley, SlicedEppsPulley


@pytest.mark.unit
def test_fused_request_preserves_cpu_and_projection_sequence():
    eager = SlicedEppsPulley(num_slices=13)
    fused = SlicedEppsPulley(num_slices=13, fused=True)
    x = torch.randn(
        23, 12, generator=torch.Generator().manual_seed(42), requires_grad=True
    )
    eager(x)
    fused.load_state_dict(eager.state_dict())
    with pytest.warns(UserWarning, match="Falling back to PyTorch") as caught:
        losses = fused(x), fused(x)
    assert len(caught) == 1
    for loss in losses:
        ref = eager(x)
        torch.testing.assert_close(loss, ref, atol=0, rtol=0)
        torch.testing.assert_close(
            torch.autograd.grad(loss, x), torch.autograd.grad(ref, x), atol=0, rtol=0
        )


@pytest.mark.gpu
def test_fused_ep_rejects_32_bit_index_overflow():
    ep = EppsPulley(fused=True).cuda()
    # Expand a scalar so the boundary check needs no large allocation.
    x = torch.empty((), device="cuda").expand(2**21, 1024)
    assert not ep._can_fuse(x)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "rows,slices,knots,dtype",
    [
        (131, 77, 17, torch.float32),
        (64, 32, 5, torch.float32),
        (1024, 1024, 17, torch.bfloat16),
        (1024, 1024, 17, torch.float16),
    ],
)
def test_fused_ep_matches_eager(rows, slices, knots, dtype):
    pytest.importorskip("triton")
    if torch.version.cuda is None or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Fused SIGReg requires NVIDIA Ampere or newer")
    from stable_pretraining.methods._sigreg_triton import _FusedMoments

    generator = torch.Generator(device="cuda").manual_seed(42)
    x = torch.randn(
        slices, rows, device="cuda", dtype=dtype, generator=generator
    ).T.requires_grad_()
    eager = EppsPulley(n_points=knots).cuda()
    fused = EppsPulley(n_points=knots, fused=True).cuda()
    with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
        ref = eager(x)
        with patch.object(_FusedMoments, "apply", wraps=_FusedMoments.apply) as call:
            out = fused(x)
            call.assert_called_once()
    upstream = torch.randn(slices, device="cuda", dtype=ref.dtype, generator=generator)
    dx = torch.autograd.grad(out, x, upstream)[0]
    expected = torch.autograd.grad(ref, x, upstream)[0]
    torch.testing.assert_close(out, ref)
    torch.testing.assert_close(dx, expected)


def _loss_and_grad(reg, x):
    with torch.autocast(
        "cuda", dtype=torch.bfloat16, enabled=x.dtype == torch.bfloat16
    ):
        loss = reg(x)
    return loss.detach(), torch.autograd.grad(loss, x)[0]


def _check_ddp(rank, rendezvous, backend, dtype):
    torch.set_num_threads(1)
    device = torch.device("cpu")
    if backend == "nccl":
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)

    # Lightning often constructs the model before initializing the process group.
    eager = SlicedEppsPulley(num_slices=128).to(device)
    x = torch.randn(512, 64, generator=torch.Generator().manual_seed(42))
    x = x.to(device=device, dtype=dtype).requires_grad_()
    loss, grad = _loss_and_grad(eager, x)
    eager.global_step.fill_(rank)  # Exercise the broadcast from rank zero.
    local = x.detach().chunk(2)[rank].requires_grad_()
    dist.init_process_group(
        backend,
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=90),
    )
    try:
        expected = grad.chunk(2)[rank] * dist.get_world_size()
        local_loss, local_grad = _loss_and_grad(eager, local)
        torch.testing.assert_close(local_loss, loss)
        torch.testing.assert_close(local_grad, expected)
        if backend == "nccl":
            from stable_pretraining.methods._sigreg_triton import _FusedMoments

            fused = SlicedEppsPulley(num_slices=128, fused=True).to(device)
            with patch.object(
                _FusedMoments, "apply", wraps=_FusedMoments.apply
            ) as call:
                fused_loss, fused_grad = _loss_and_grad(fused, local)
                call.assert_called_once()
            torch.testing.assert_close(fused_loss, loss)
            torch.testing.assert_close(fused_grad, expected)
            torch.testing.assert_close(fused_loss, local_loss)
            torch.testing.assert_close(fused_grad, local_grad)
    finally:
        dist.destroy_process_group()


@pytest.mark.unit
@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo unavailable")
def test_sigreg_ddp_matches_full_batch(tmp_path):
    torch.multiprocessing.spawn(
        _check_ddp, args=((tmp_path / "gloo").as_uri(), "gloo", torch.float32), nprocs=2
    )


@pytest.mark.ddp
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_sigreg_ddp_matches_full_batch(tmp_path, dtype):
    pytest.importorskip("triton")
    if not dist.is_nccl_available() or any(
        torch.cuda.get_device_capability(i)[0] < 8 for i in range(2)
    ):
        pytest.skip(
            "Fused SIGReg DDP requires NCCL and two NVIDIA Ampere or newer GPUs"
        )
    torch.multiprocessing.spawn(
        _check_ddp, args=((tmp_path / "nccl").as_uri(), "nccl", dtype), nprocs=2
    )
