"""First-order VICReg regularization on two gathered views.

For centered Z, G = ZZᵀ/(B-1) and C = ZᵀZ/(B-1) have the same
squared Frobenius norm. Subtract the squared feature variances from
||G||². Before centering and feature averaging the covariance derivative
is 4 (GZ - Z diag(C)) / (B-1). The similarity term remains rank-local.
"""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _stats(X, Y, Z, E, B: tl.constexpr, D: tl.constexpr, C: tl.constexpr):
    cols = tl.program_id(0) * C + tl.arange(0, C)
    ix = tl.arange(0, B)[:, None] * D + cols[None, :]
    x = tl.load(X + ix).to(tl.float32)
    y = tl.load(Y + ix).to(tl.float32)
    a = x - (tl.sum(x, axis=0) / B)[None, :]
    b = y - (tl.sum(y, axis=0) / B)[None, :]
    tl.store(Z + ix, a)
    tl.store(Z + B * D + ix, b)
    tl.store(E + cols, tl.sum(a * a, axis=0) / (B - 1))
    tl.store(E + D + cols, tl.sum(b * b, axis=0) / (B - 1))


@triton.jit
def _symmetric(
    Z,
    Out,
    B: tl.constexpr,
    D: tl.constexpr,
    M: tl.constexpr,
    SPLIT: tl.constexpr,
    K: tl.constexpr,
):
    # Fold two corners of the square into the lower triangle.
    pair = tl.program_id(0)
    width: tl.constexpr = B // M
    ri = pair % width
    ci = pair // width
    s = tl.program_id(1)
    view = tl.program_id(2)
    if ri < ci:
        ri = width - 1 - ri
        ci = width - ci
    rows = ri * M + tl.arange(0, M)
    cols = ci * M + tl.arange(0, M)
    k = tl.arange(0, K) + s * (D // SPLIT)
    acc = tl.full((M, M), 0.0, tl.float32)
    for j in range(0, D // (K * SPLIT)):
        a = tl.load(Z + view * B * D + rows[:, None] * D + k[None, :] + j * K)
        b = tl.load(Z + view * B * D + cols[:, None] * D + k[None, :] + j * K)
        acc = tl.dot(a, tl.trans(b), acc, input_precision="ieee")
    base = Out + (view * SPLIT + s) * B * B
    tl.store(base + rows[:, None] * B + cols[None, :], acc)
    if ri != ci:
        tl.store(base + cols[:, None] * B + rows[None, :], tl.trans(acc))


@triton.jit
def _guard_rows(
    Z,
    E,
    P,
    Total,
    Residual,
    Parts,
    Grad,
    std_weight,
    cov_weight,
    eps,
    B: tl.constexpr,
    D: tl.constexpr,
):
    # Each program owns 64 rows by
    # 16 columns. The cold branch uses the full batch for each covariance.
    v = tl.program_id(1)
    tile = tl.program_id(0)
    t = tile % (D // 16)
    group = tile // (D // 16)
    cols = t * 16 + tl.arange(0, 16)
    row = tl.arange(0, 64)
    idx = v * B * D + (group * 64 + row[:, None]) * D + cols[None, :]
    z = tl.load(Z + idx)
    e = tl.load(E + v * D + cols)
    r = tl.load(Residual + v)
    # Near cancellation, recompute off-diagonal tiles directly on device.
    if r > 0.01 * tl.load(Total + v):
        g = tl.load(P + idx) - z * e[None, :]
        part = tl.where(tile == 0, r, 0.0)
    else:
        part = 0.0
        g = tl.full((64, 16), 0.0, tl.float32)
        for j in tl.range(0, D // 16, num_stages=1):
            k = j * 16 + tl.arange(0, 16)
            c = tl.full((16, 16), 0.0, tl.float32)
            for a in tl.range(0, B // 64, num_stages=1, loop_unroll_factor=1):
                base = Z + v * B * D + (a * 64 + row[:, None]) * D
                x = tl.load(base + k[None, :])
                y = tl.load(base + cols[None, :])
                # Normalize each 64-row partial before adding it to bound
                # the length of the FP32 dot-product accumulation chain.
                c += tl.dot(tl.trans(x), y, input_precision="ieee") / (B - 1)
            off = tl.where(k[:, None] == cols[None, :], 0.0, c)
            part += tl.sum(off * off)
            own = tl.load(Z + v * B * D + (group * 64 + row[:, None]) * D + k[None, :])
            g = tl.dot(own, off, g, input_precision="ieee")
        part = tl.where(group == 0, part, 0.0)
    std = tl.sqrt(e + eps)
    slope = tl.where(std < 1.0, -std_weight / ((B - 1) * std), 0.0)
    h = g * (4.0 * cov_weight / (B - 1)) + z * slope[None, :]
    tl.store(Parts + v * (D // 16) * (B // 64) + tile, part)
    tl.store(Grad + idx, h)


class _FusedVCReg(torch.autograd.Function):
    """Compute both regularizers and save only their first derivatives."""

    @staticmethod
    def forward(ctx, x, y, std_coeff, cov_coeff, epsilon):
        b, d = x.shape
        std_weight = std_coeff / 2
        with torch.cuda.device(x.device), torch.autocast("cuda", enabled=False):
            z = torch.empty((2, b, d), device=x.device, dtype=torch.float32)
            variance = z.new_empty(2, d)
            _stats[(d // 16,)](x, y, z, variance, b, d, 16, num_warps=4)

            # Split the feature reduction eight ways to fill the GPU even
            # when the sample Gram matrix has only a few 64 x 64 tiles.
            blocks = b // 64
            partial = z.new_empty(2, 8, b, b)
            _symmetric[(blocks * (blocks + 1) // 2, 8, 2)](
                z, partial, b, d, 64, 8, 32, num_warps=4, num_stages=2
            )
            gram = partial.sum(1) / (b - 1)
            total = gram.square().sum((1, 2))
            residual = total - variance.square().sum(1)
            product = torch.bmm(gram, z)
            n = blocks * (d // 16)
            parts = z.new_empty(2, n)
            grad = torch.empty_like(z)
            _guard_rows[(n, 2)](
                z,
                variance,
                product,
                total,
                residual,
                parts,
                grad,
                std_weight,
                cov_coeff,
                epsilon,
                b,
                d,
                num_warps=4,
                num_stages=1,
            )
            # Backpropagate through centering.
            ctx.save_for_backward(grad - grad.mean(1, keepdim=True))
            ctx.dtype = x.dtype
            hinge = torch.relu(1 - (variance + epsilon).sqrt()).sum()
            return (std_weight * hinge + cov_coeff * parts.sum()) / d

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream):
        (grad,) = ctx.saved_tensors
        dx, dy = (grad * (upstream / grad.shape[-1])).to(ctx.dtype).unbind()
        return dx, dy, None, None, None
