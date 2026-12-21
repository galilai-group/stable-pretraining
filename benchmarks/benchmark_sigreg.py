"""Measure SIGReg forward and backward, including random projections, on one GPU.

Run `python benchmarks/benchmark_sigreg.py` with the checkout installed.
Memory is peak allocation above the input and module footprint.
"""

from statistics import median

import torch

from stable_pretraining.methods.lejepa import SlicedEppsPulley


def _measure(reg: SlicedEppsPulley, x: torch.Tensor, steps: int) -> tuple[float, float]:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start.record()
    for _ in range(steps):
        torch.autograd.grad(reg(x), x)
    end.record()
    end.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    return start.elapsed_time(end) / steps, peak / 2**20


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("SIGReg benchmarking requires CUDA.")
    torch.manual_seed(42)
    print(torch.__version__, torch.cuda.get_device_name())
    variants = {
        "eager": SlicedEppsPulley().cuda(),
        "fused": SlicedEppsPulley(fused=True).cuda(),
    }
    for n in (256, 1024, 4096):
        x = torch.randn(n, 512, device="cuda", requires_grad=True)
        if not variants["fused"].ep._can_fuse(x):
            raise SystemExit("Requires Triton and NVIDIA Ampere or newer.")
        # Matching call counts keep the projection seeds aligned across variants.
        for reg in variants.values():
            _measure(reg, x, 10)
        times = {name: [] for name in variants}
        peaks = {}
        for i in range(7):
            for name in variants if i % 2 == 0 else reversed(variants):
                ms, peaks[name] = _measure(variants[name], x, 40)
                times[name].append(ms)
        for name in variants:
            print(
                f"N={n:4} {name:5} {median(times[name]):.4f} ms {peaks[name]:.2f} MiB"
            )
