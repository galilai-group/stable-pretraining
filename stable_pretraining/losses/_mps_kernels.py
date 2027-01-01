"""Optional Metal (MPS) fused kernels for distribution regularizers.

Isolated leaf module that compiles inline Metal shaders via
``torch.mps.compile_shader`` (PyTorch >= 2.6) on first use. Both kernels
require full precision (``float32``; MPS autocast falls back to PyTorch) and
support first-order gradients only (``once_differentiable``). Callers fall back
transparently to the canonical pure-PyTorch path on CPU, CUDA, older PyTorch
versions, autocast, or unsupported shapes.
"""

from __future__ import annotations

import functools
import torch

_VISREG_MAX_BATCH = 1024

_EPPS_PULLEY_MSL = r"""
#include <metal_stdlib>
using namespace metal;

kernel void ep_fwd(
    device const float* x [[buffer(0)]],
    device const float* t [[buffer(1)]],
    device float* cos_m [[buffer(2)]],
    device float* sin_m [[buffer(3)]],
    constant int& N [[buffer(4)]],
    constant int& S [[buffer(5)]],
    constant int& P [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int s = gid.x;
    int p = gid.y;
    if (s >= S || p >= P) return;

    float tp = t[p];
    float c_acc = 0.0f;
    float s_acc = 0.0f;
    for (int n = 0; n < N; ++n) {
        float c_val;
        float s_val = sincos(x[n * S + s] * tp, c_val);
        c_acc += c_val;
        s_acc += s_val;
    }
    float invN = 1.0f / float(N);
    cos_m[s * P + p] = c_acc * invN;
    sin_m[s * P + p] = s_acc * invN;
}

kernel void ep_bwd(
    device const float* x [[buffer(0)]],
    device const float* t [[buffer(1)]],
    device const float* phi [[buffer(2)]],
    device const float* weights [[buffer(3)]],
    device const float* cos_m [[buffer(4)]],
    device const float* sin_m [[buffer(5)]],
    device const float* grad_out [[buffer(6)]],
    device float* grad_x [[buffer(7)]],
    constant int& N [[buffer(8)]],
    constant int& S [[buffer(9)]],
    constant int& P [[buffer(10)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int s = gid.x;
    int n = gid.y;
    if (s >= S || n >= N) return;

    float xn = x[n * S + s];
    float g = 0.0f;
    int sp_base = s * P;
    for (int p = 0; p < P; ++p) {
        float tp = t[p];
        float c_val;
        float s_val = sincos(xn * tp, c_val);
        float w2 = 2.0f * weights[p];
        float dc = w2 * (cos_m[sp_base + p] - phi[p]);
        float ds = w2 * sin_m[sp_base + p];
        g += (-dc * s_val + ds * c_val) * tp;
    }
    grad_x[n * S + s] = g * grad_out[s];
}
"""

_VISREG_SHAPE_MSL = r"""
#include <metal_stdlib>
using namespace metal;

kernel void visreg_shape_bitonic(
    device const float* p [[buffer(0)]],
    device const float* target [[buffer(1)]],
    device float* row_loss [[buffer(2)]],
    device float* grad_p [[buffer(3)]],
    constant int& M [[buffer(4)]],
    constant int& B [[buffer(5)]],
    constant int& N_pad [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if ((int)tg_id >= M) return;
    threadgroup float vals[1024];
    threadgroup ushort idxs[1024];

    int base = (int)tg_id * B;
    if ((int)tid < B) {
        vals[tid] = p[base + tid];
        idxs[tid] = (ushort)tid;
    } else {
        vals[tid] = INFINITY;
        idxs[tid] = (ushort)tid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 2; k <= (uint)N_pad; k <<= 1) {
        for (uint j = k >> 1; j > 0; j >>= 1) {
            uint ixj = tid ^ j;
            if (ixj > tid) {
                bool asc = ((tid & k) == 0);
                float a = vals[tid];
                float b = vals[ixj];
                if ((asc && a > b) || (!asc && a < b)) {
                    vals[tid] = b;
                    vals[ixj] = a;
                    ushort ia = idxs[tid];
                    idxs[tid] = idxs[ixj];
                    idxs[ixj] = ia;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if ((int)tid < B) {
        float diff = vals[tid] - target[tid];
        float scale = 2.0f / float(M * B);
        if ((int)idxs[tid] < B) {
            grad_p[base + idxs[tid]] = diff * scale;
        }
        vals[tid] = diff * diff;
    } else {
        if ((int)idxs[tid] < B) {
            grad_p[base + idxs[tid]] = vals[tid];
        }
        vals[tid] = isnan(vals[tid]) ? NAN : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = (uint)N_pad >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            vals[tid] += vals[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        row_loss[tg_id] = vals[0] / float(B);
    }
}
"""


def mps_kernels_available() -> bool:
    """Return True if runtime Metal shader compilation is available."""
    return torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader")


@functools.lru_cache(maxsize=1)
def _epps_pulley_lib():
    return torch.mps.compile_shader(_EPPS_PULLEY_MSL)


@functools.lru_cache(maxsize=1)
def _visreg_shape_lib():
    return torch.mps.compile_shader(_VISREG_SHAPE_MSL)


class _FusedEppsPulleyMPS(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        t: torch.Tensor,
        phi: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        x_c = x.contiguous()
        t_c = t.contiguous()
        phi_c = phi.contiguous()
        w_c = weights.contiguous()
        N, S = x_c.shape
        P = t_c.shape[0]
        cos_m = torch.empty((S, P), device=x_c.device, dtype=torch.float32)
        sin_m = torch.empty((S, P), device=x_c.device, dtype=torch.float32)
        _epps_pulley_lib().ep_fwd(x_c, t_c, cos_m, sin_m, N, S, P, threads=(S, P))
        err = (cos_m - phi_c).square() + sin_m.square()
        out = (err @ w_c) * N
        ctx.save_for_backward(x_c, t_c, phi_c, w_c, cos_m, sin_m)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_c, t_c, phi_c, w_c, cos_m, sin_m = ctx.saved_tensors
        N, S = x_c.shape
        P = t_c.shape[0]
        grad_out_c = grad_out.contiguous()
        grad_x = torch.empty_like(x_c)
        _epps_pulley_lib().ep_bwd(
            x_c,
            t_c,
            phi_c,
            w_c,
            cos_m,
            sin_m,
            grad_out_c,
            grad_x,
            N,
            S,
            P,
            threads=(S, N),
        )
        return grad_x, None, None, None


class _FusedVISRegShapeMPS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, p_mb: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p_c = p_mb.contiguous()
        target_c = target.contiguous()
        M, B = p_c.shape
        n_pad = 1 << (B - 1).bit_length()
        row_loss = torch.empty(M, device=p_c.device, dtype=torch.float32)
        grad_p = torch.empty_like(p_c)
        _visreg_shape_lib().visreg_shape_bitonic(
            p_c,
            target_c,
            row_loss,
            grad_p,
            M,
            B,
            n_pad,
            threads=(M * n_pad,),
            group_size=(n_pad,),
        )
        ctx.save_for_backward(grad_p)
        return row_loss.mean()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        (grad_p,) = ctx.saved_tensors
        return grad_p * grad_out, None


def epps_pulley_mps(
    x: torch.Tensor,
    t: torch.Tensor,
    phi: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Fused MPS Metal implementation of univariate Epps-Pulley statistics.

    Requires full precision (``float32``; autocast falls back to PyTorch) and
    supports first-order gradients only.

    Args:
        x: Projected samples of shape ``[N, S]`` on MPS in float32.
        t: Integration grid of shape ``[P]``.
        phi: Standard-normal characteristic function values of shape ``[P]``.
        weights: Quadrature weights of shape ``[P]``.

    Returns:
        Per-slice Epps-Pulley statistic of shape ``[S]``.
    """
    return _FusedEppsPulleyMPS.apply(x, t, phi, weights)


def can_use_visreg_mps_kernel(p: torch.Tensor) -> bool:
    """Return True if ``p`` (``[V, B, K]``) can use the fused MPS sort kernel."""
    if (
        p.device.type != "mps"
        or p.dtype != torch.float32
        or not (1 <= p.shape[1] <= _VISREG_MAX_BATCH)
        or not mps_kernels_available()
        or torch.is_autocast_enabled("mps")
    ):
        return False
    n_pad = 1 << (p.shape[1] - 1).bit_length()
    max_threads = _visreg_shape_lib().visreg_shape_bitonic.max_threads_per_threadgroup
    return n_pad <= max_threads


def visreg_shape_loss_mps(p: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Fused MPS Metal implementation of the VISReg sorted-quantile MSE term.

    Requires full precision (``float32``; autocast falls back to PyTorch) and
    supports first-order gradients only.

    Args:
        p: Projected embeddings of shape ``[V, B, K]`` on MPS in float32.
        target: Theoretical standard-normal quantiles of shape ``[B]``.

    Returns:
        Scalar mean squared error between sorted projections and ``target``.
    """
    V, B, K = p.shape
    p_mb = p.transpose(1, 2).reshape(V * K, B)
    return _FusedVISRegShapeMPS.apply(p_mb, target)
