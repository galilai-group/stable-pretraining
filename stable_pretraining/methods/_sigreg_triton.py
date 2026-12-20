"""Tiled characteristic-function means for LeJEPA's uniform SIGReg grid."""

import torch
import triton
import triton.language as tl


@triton.jit
def _moments(
    X,
    T,
    Sums,
    GradCos,
    GradSin,
    GradX,
    n,
    slices,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    cols = tl.program_id(1) * BLOCK_S + tl.arange(0, BLOCK_S)
    mask = (rows[:, None] < n) & (cols[None, :] < slices)
    index = rows[:, None] * slices + cols[None, :]
    x = tl.load(X + index, mask, 0.0).to(tl.float32)

    # On a uniform grid, exp(i*x*t[k]) advances by the same rotation at each knot.
    angle = x * tl.load(T + 1)
    cos_step, sin_step = tl.cos(angle), tl.sin(angle)
    c = tl.full((BLOCK_N, BLOCK_S), 1.0, tl.float32)
    s = tl.full((BLOCK_N, BLOCK_S), 0.0, tl.float32)
    dx = tl.full((BLOCK_N, BLOCK_S), 0.0, tl.float32)
    for k in tl.static_range(K):
        if GradX is None:
            offset = (tl.program_id(0) * 2 * K + k) * slices + cols
            # Padded rows have sin(0) = 0 but cos(0) = 1.
            tl.store(Sums + offset, tl.sum(tl.where(mask, c, 0.0), 0), cols < slices)
            tl.store(Sums + offset + K * slices, tl.sum(s, 0), cols < slices)
        else:
            dc = tl.load(GradCos + k * slices + cols, cols < slices, 0.0)
            ds = tl.load(GradSin + k * slices + cols, cols < slices, 0.0)
            dx += tl.load(T + k) * (ds[None, :] * c - dc[None, :] * s)
        c, s = c * cos_step - s * sin_step, s * cos_step + c * sin_step

    if GradX is not None:
        tl.store(GradX + index, dx / n, mask)


class _FusedMoments(torch.autograd.Function):
    """Recompute phases in backward instead of saving [samples, slices, knots]."""

    @staticmethod
    def forward(
        ctx, x: torch.Tensor, t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n, slices = x.shape
        grid = (triton.cdiv(n, 64), triton.cdiv(slices, 32))
        sums = x.new_empty((grid[0], 2, t.numel(), slices), dtype=torch.float32)
        with torch.cuda.device(x.device):
            _moments[grid](x, t, sums, None, None, None, n, slices, t.numel(), 64, 32)
        ctx.save_for_backward(x, t)
        cos, sin = sums.sum(0) / n
        return cos.T, sin.T

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(
        ctx, grad_cos: torch.Tensor, grad_sin: torch.Tensor
    ) -> tuple[torch.Tensor, None]:
        x, t = ctx.saved_tensors
        n, slices = x.shape
        dx = torch.empty_like(x)
        grid = (triton.cdiv(n, 32), triton.cdiv(slices, 32))
        with torch.cuda.device(x.device):
            _moments[grid](
                x,
                t,
                None,
                grad_cos.T.contiguous(),
                grad_sin.T.contiguous(),
                dx,
                n,
                slices,
                t.numel(),
                32,
                32,
            )
        return dx, None
