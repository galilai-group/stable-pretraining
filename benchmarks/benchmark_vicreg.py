"""Compare VICReg forward + backward time and incremental CUDA allocation.

Run python benchmarks/benchmark_vicreg.py with the checkout installed.
Add --compile to include both compiled variants. Excludes compilation time.
"""

import argparse
from statistics import median

import torch

from stable_pretraining.losses import VICRegLoss


def _measure(fn, views, steps):
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start.record()
    for _ in range(steps):
        with torch.autocast(
            "cuda", dtype=views[0].dtype, enabled=views[0].dtype != torch.float32
        ):
            loss = fn(*views)
        torch.autograd.grad(loss, views)
    end.record()
    end.synchronize()
    peak = (torch.cuda.max_memory_allocated() - base) / 2**20
    return start.elapsed_time(end) / steps, peak


def benchmark(args, width):
    dtype = getattr(torch, args.dtype)
    variants = {"pytorch": VICRegLoss(), "triton": VICRegLoss(fused=True)}
    if args.compile:
        for name, fn in list(variants.items()):
            variants["compiled_" + name] = torch.compile(
                fn, fullgraph=True, dynamic=False
            )

    times = {name: [] for name in variants}
    peaks = dict.fromkeys(variants, 0.0)
    for trial in range(args.trials):
        views = tuple(
            torch.randn(
                args.batch, width, device="cuda", dtype=dtype, requires_grad=True
            )
            for _ in range(2)
        )
        if not variants["triton"]._can_fuse(*views):
            raise SystemExit(
                "Requires Triton, NVIDIA Ampere or newer, and TF32 matmul disabled."
            )
        for fn in variants.values():
            _measure(fn, views, 10)
        for i in range(7):
            order = list(variants)
            shift = (7 * trial + i) % len(order)
            for name in order[shift:] + order[:shift]:
                ms, mib = _measure(variants[name], views, 40)
                times[name].append(ms)
                peaks[name] = max(peaks[name], mib)
    for name, values in times.items():
        print(
            f"{args.dtype} B={args.batch} D={width} {name} {median(values):.4f} ms {peaks[name]:.2f} MiB"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--batch", type=int, choices=(256, 512), default=256)
    parser.add_argument(
        "--dtype", choices=("float32", "float16", "bfloat16"), default="float32"
    )
    parser.add_argument("--trials", type=int, default=6)
    args = parser.parse_args()
    if args.trials < 1 or not torch.cuda.is_available():
        parser.error("At least one trial and a CUDA GPU are required.")
    torch.manual_seed(42)
    print(torch.__version__, torch.cuda.get_device_name(), args)
    for width in (2048, 4096, 8192):
        benchmark(args, width)
