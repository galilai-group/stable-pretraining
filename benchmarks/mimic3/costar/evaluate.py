"""Score trained MIMIC-III models and summarize counterfactual RMSE."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from . import data
from .common import numerical_environment, read_json, require, write_json
from .evaluation import (
    ARMS,
    HORIZONS,
    REPORT_HORIZONS,
    SSL_METHOD,
    STAGES,
    SUPERVISED_CHECKPOINT_POLICY,
    TRAINING_BACKEND,
    counterfactual,
    restore,
)

SEEDS = data.PUBLISHED_SEEDS
IDENTITY = ("seed", "budget", "arm", "stage")


def case_key(row: dict[str, Any]) -> tuple[Any, ...]:
    """Identify one seed, budget, initialization arm, and evaluation stage.

    Args:
        row: Saved evaluation record.

    Returns:
        The four-part case identity.
    """
    return tuple(row[name] for name in IDENTITY)


def check_cases(rows: list[dict[str, Any]]) -> None:
    """Require each of the twenty paired evaluation cases exactly once.

    Args:
        rows: Saved evaluation records.
    """
    expected = {
        (seed, "full", arm, stage) for seed in SEEDS for arm in ARMS for stage in STAGES
    }
    require(len(rows) == len(expected), f"Expected exactly {len(expected)} cases.")
    require({case_key(row) for row in rows} == expected, "Missing or duplicate cases.")


def evaluate(run: Path, device: str) -> None:
    """Score the validation-selected source and target models.

    Args:
        run: Directory containing the training outputs.
        device: PyTorch device used for model inference.
    """
    output = run / "evaluation" / "evaluation.json"
    require(not output.exists(), f"Evaluation already exists: {output}")
    protocol = read_json(run / "protocol.json")
    require(
        protocol.get("ssl_method") == SSL_METHOD
        and protocol.get("training_backend") == TRAINING_BACKEND,
        "Expected training outputs from the COSTAR benchmark run with spt.Manager.",
    )
    require(
        protocol.get("supervised_checkpoint") == SUPERVISED_CHECKPOINT_POLICY,
        "Expected source and target checkpoints selected on factual validation loss.",
    )
    checkpoints = {
        (seed, "full", arm, stage): run
        / f"seed{seed}"
        / "full"
        / arm
        / stage
        / "best.pt"
        for seed in SEEDS
        for arm in ARMS
        for stage in STAGES
    }
    for checkpoint in checkpoints.values():
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing benchmark checkpoint: {checkpoint}")

    results = []
    for (seed, budget, arm, stage), checkpoint in checkpoints.items():
        model = restore(checkpoint, device)
        results.append(
            {
                "seed": seed,
                "budget": budget,
                "arm": arm,
                "stage": stage,
                "metrics": counterfactual(model, device, seed),
            }
        )
        del model
    write_json(output, results)


def summarize(evaluation_path: Path) -> dict[str, Any]:
    """Recompute the PR table from saved squared-error sums and counts.

    Args:
        evaluation_path: JSON file containing all twenty aggregate evaluation records.

    Returns:
        Full-precision per-seed values, group means, sample SDs, and relative changes.
    """
    records = read_json(evaluation_path)
    check_cases(records)
    values = {}
    seed_results = []
    for record in records:
        metric = record["metrics"]
        sse = metric["squared_error_sum_per_horizon_and_outcome"]
        counts = metric["target_count_per_horizon"]
        require(len(sse) == len(counts) == HORIZONS, "Expected eleven saved horizons.")
        rmse = []
        for pair, count in zip(sse, counts, strict=True):
            require(
                len(pair) == 2 and all(math.isfinite(x) and x >= 0 for x in pair),
                "Invalid per-outcome SSE.",
            )
            require(
                isinstance(count, int) and not isinstance(count, bool) and count > 0,
                "Invalid valid-origin count.",
            )
            rmse.append(math.sqrt(sum(pair) / count))
        value = mean(rmse[:REPORT_HORIZONS])
        if "mean_rmse6" in metric:
            require(
                math.isclose(value, metric["mean_rmse6"], rel_tol=1e-12, abs_tol=1e-12),
                "Saved aggregate disagrees with SSE/counts.",
            )
        values[case_key(record)] = value
        seed_results.append(
            {
                **{name: record[name] for name in IDENTITY},
                "rmse_h1_h6": value,
                "rmse_per_horizon": rmse,
            }
        )
    table = []
    for stage, label in (
        ("source", "Zero-shot"),
        ("target", "After target fine-tuning"),
    ):
        random = [values[(seed, "full", "random", stage)] for seed in SEEDS]
        ssl = [values[(seed, "full", "ssl", stage)] for seed in SEEDS]
        require(mean(random) > 0, "Relative RMSE change requires a positive baseline.")
        table.append(
            {
                "evaluation": label,
                "without_ssl_mean": mean(random),
                "without_ssl_sample_sd": stdev(random),
                "ssl_mean": mean(ssl),
                "ssl_sample_sd": stdev(ssl),
                "relative_change_percent": 100 * (mean(ssl) / mean(random) - 1),
            }
        )
    return {
        "seeds": list(SEEDS),
        "sample_sd_ddof": 1,
        "table": table,
        "seed_results": seed_results,
    }


def format_table(summary: dict[str, Any]) -> str:
    """Format aggregate statistics as the four-column PR results table.

    Args:
        summary: Dictionary returned by summarize.

    Returns:
        Markdown table with the published rounding.
    """
    lines = [
        "| Target-domain evaluation | Without SSL | With SSL pretraining | Relative RMSE change |",
        "|---|---:|---:|---:|",
    ]
    for row in summary["table"]:
        lines.append(
            f"| {row['evaluation']} | {row['without_ssl_mean']:.5f} ± "
            f"{row['without_ssl_sample_sd']:.5f} | {row['ssl_mean']:.5f} ± "
            f"{row['ssl_sample_sd']:.5f} | {row['relative_change_percent']:+.3f}% |"
        )
    return "\n".join(lines)


def main() -> None:
    """Run counterfactual inference or summarize saved metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    scoring = commands.add_parser("evaluate")
    scoring.add_argument("--run-dir", type=Path, required=True)
    scoring.add_argument("--data-catalog", type=Path, required=True)
    scoring.add_argument("--device", default="cuda")
    summary = commands.add_parser("summarize")
    summary.add_argument("--evaluation", type=Path, required=True)
    summary.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "summarize":
        result = summarize(args.evaluation)
        if args.output:
            require(not args.output.exists(), "Summary output already exists.")
            write_json(args.output, result)
        print(format_table(result))
        return
    data.configure_catalog(args.data_catalog)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    numerical_environment()
    evaluate(args.run_dir.resolve(), args.device)


if __name__ == "__main__":
    main()
