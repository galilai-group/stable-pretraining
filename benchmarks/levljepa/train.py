"""Run one side of a published CC12M comparison on one BF16-capable GPU."""

import argparse
import runpy
import sys
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/levljepa_flickr8k.py"
INITIAL = {
    42: "93b61d304f09194a41899ec20f254ec9799cfc0ac8f7fe77f78ba7587b22c5af",
    44: "17d45755e9ad53cc7e5ef75ec7fbcf64a28f19bf36d239b11837cd99a8bf8bcf",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recipe", required=True, choices=["128k", "1m-5000", "1m-10000"]
    )
    parser.add_argument("--method", required=True, choices=["levljepa", "clip"])
    parser.add_argument("--seed", required=True, type=int, choices=[42, 44])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer", default="gpt2")
    args = parser.parse_args()
    small = args.recipe == "128k"
    if not small and args.seed != 42:
        parser.error("The 1M experiments used seed 42")
    peak = 5e-5 if args.method == "clip" else (1e-4 if small else 2e-4)
    options = {
        "profile": "base",
        "accelerator": "gpu",
        "precision": "bf16-mixed",
        "method": args.method,
        "seed": args.seed,
        "tokenizer": args.tokenizer,
        "manifest-root": args.data,
        "output": args.output,
        "train-samples": 128000 if small else 1000000,
        "val-samples": 1000,
        "batch-size": 32 if small else 256,
        "threads": 2,
        "workers": 2 if small else 0,
        "max-steps": 50000 if small else int(args.recipe.split("-")[1]),
        "lr": peak,
        "warmup-steps": 1000 if small else 500,
        "warmup-start-lr": 2e-6 if small else peak * 0.01,
        "gradient-clip-val": 1.0,
        "predictor-dropout": 0 if small else 0.1,
        "lambda-vision": 0.02 if small else 0.01,
        "lambda-text": 0.02 if small else 0.01,
        "expected-shared-sha256": INITIAL[args.seed],
    }
    if small:
        import torch

        torch.set_float32_matmul_precision("high")
    command = [str(EXAMPLE)]
    for key, value in options.items():
        command.extend([f"--{key}", str(value)])
    sys.argv = command
    runpy.run_path(str(EXAMPLE), run_name="__main__")


if __name__ == "__main__":
    main()
