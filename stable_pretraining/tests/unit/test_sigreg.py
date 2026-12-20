"""Check LeJEPA's optional fused SIGReg against the PyTorch statistic."""

from unittest.mock import patch

import pytest
import torch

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
    for _ in range(2):
        ref = eager(x)
        loss = fused(x)
        torch.testing.assert_close(loss, ref, atol=0, rtol=0)
        torch.testing.assert_close(
            torch.autograd.grad(loss, x), torch.autograd.grad(ref, x), atol=0, rtol=0
        )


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
