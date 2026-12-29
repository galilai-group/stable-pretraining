"""SIGReg: the sliced Epps-Pulley goodness-of-fit test of LeJEPA."""

from functools import cache
from importlib.util import find_spec

import torch
import torch.nn as nn
from torch.distributed import ReduceOp

from stable_pretraining.utils import distributed

__all__ = ["EppsPulley", "SlicedEppsPulley"]


@cache
def _supports_triton(device: torch.device) -> bool:
    return (
        torch.version.cuda is not None
        and torch.cuda.get_device_capability(device)[0] >= 8
        and find_spec("triton") is not None
    )


class EppsPulley(nn.Module):
    """Epps-Pulley goodness-of-fit test for univariate normality.

    Projects data onto a grid of points and computes the Epps-Pulley statistic.

    :param t_max: Integration upper bound.
    :param n_points: Number of integration points.
    :param fused: Use the optional first-order fused kernel (Triton on CUDA,
        Metal on MPS). The Metal path requires full precision (float32;
        autocast falls back to PyTorch) and single-device execution.
    """

    def __init__(self, t_max: float = 3.0, n_points: int = 17, fused: bool = False):
        super().__init__()
        assert n_points % 2 == 1
        self.fused = fused
        self._warned_fallback = False

        t = torch.linspace(0, t_max, n_points)
        dt = t_max / (n_points - 1)
        self.register_buffer("t", t)

        phi = (-0.5 * t**2).exp()
        self.register_buffer("phi", phi)

        weights = torch.full((n_points,), 2 * dt)
        weights[[0, -1]] = dt
        self.register_buffer("weights", weights * phi)

    def _can_fuse(self, x: torch.Tensor) -> bool:
        # Bound the unrolled rotation to limit compilation cost and rounding error.
        return (
            x.is_cuda
            and not torch.compiler.is_compiling()
            and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and 0 < x.numel() < 2**31  # The kernel uses 32-bit input offsets.
            and self.t.dtype == torch.float32
            and self.t.numel() <= 33
            and _supports_triton(x.device)
        )

    def _can_fuse_mps(self, x: torch.Tensor) -> bool:
        if (
            distributed.get_world_size() != 1
            or x.device.type != "mps"
            or torch.compiler.is_compiling()
            or torch.is_autocast_enabled("mps")
            or x.dtype != torch.float32
            or self.t.dtype != torch.float32
        ):
            return False
        from stable_pretraining.losses._mps_kernels import mps_kernels_available

        return mps_kernels_available()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """:param x: Samples [N, S] (N samples, S slices).

        :return: Per-slice statistic [S].
        """
        if self.fused and self._can_fuse_mps(x):
            from stable_pretraining.losses._mps_kernels import epps_pulley_mps

            return epps_pulley_mps(x, self.t, self.phi, self.weights)

        N = x.size(0)
        if self.fused and self._can_fuse(x):
            from stable_pretraining.methods._sigreg_triton import _FusedMoments

            cos_mean, sin_mean = _FusedMoments.apply(x.contiguous(), self.t)
        else:
            if self.fused and not self._warned_fallback:
                distributed.rank_zero_warn(
                    "Fused SIGReg is unavailable for this input or environment. "
                    "Falling back to PyTorch."
                )
                self._warned_fallback = True
            x_t = x.unsqueeze(-1) * self.t
            cos_mean = x_t.cos().mean(0)
            sin_mean = x_t.sin().mean(0)

        cos_mean = distributed.all_reduce(cos_mean, op=ReduceOp.AVG)
        sin_mean = distributed.all_reduce(sin_mean, op=ReduceOp.AVG)

        err = (cos_mean - self.phi).square() + sin_mean.square()
        return (err @ self.weights) * N * distributed.get_world_size()


class SlicedEppsPulley(nn.Module):
    """Sliced Epps-Pulley goodness-of-fit test for multivariate normality.

    Projects data onto random 1-D directions and averages the univariate
    Epps-Pulley statistics.  A synchronised step counter seeds the random
    projections so all DDP ranks sample identical directions.

    :param num_slices: Number of random 1-D projections.
    :param t_max: EP integration upper bound.
    :param n_points: EP quadrature nodes.
    :param fused: Request first-order fused Epps-Pulley statistics (Triton on
        CUDA, or full-precision Metal on MPS where autocast falls back to
        PyTorch).
    """

    def __init__(
        self,
        num_slices: int = 1024,
        t_max: float = 3.0,
        n_points: int = 17,
        fused: bool = False,
    ):
        super().__init__()
        self.num_slices = num_slices
        self.ep = EppsPulley(t_max=t_max, n_points=n_points, fused=fused)
        self.register_buffer("global_step", torch.zeros((), dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """:param x: Embeddings [N, D].

        :return: Scalar mean EP statistic.
        """
        with torch.no_grad():
            if distributed.is_dist_avail_and_initialized():
                torch.distributed.broadcast(self.global_step, src=0)

            g = torch.Generator(device=x.device).manual_seed(self.global_step.item())
            A = torch.randn(x.size(-1), self.num_slices, device=x.device, generator=g)
            A = A / A.norm(p=2, dim=0)
            self.global_step.add_(1)

        proj = x @ A
        return self.ep(proj).mean()
