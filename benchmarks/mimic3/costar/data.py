"""Read the prepared MIMIC-III cohorts for COSTAR training and evaluation."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .common import read_json


DATA_CATALOG: Path | None = None
PUBLISHED_SEEDS = (17, 43, 44, 91, 95)
FACTUAL_SPLITS = ("source_train", "source_val", "target_train", "target_val")
FACTUAL_KEYS = (
    "dynamic_history",
    "static_features",
    "valid_mask",
    "current_treatments",
    "next_outcomes",
)
HORIZONS = 11


def configure_catalog(path: Path) -> None:
    """Select the local schema-1 catalog used by the evaluation data readers.

    Args:
        path: Existing catalog JSON. Relative paths are resolved when configured.

    Raises:
        FileNotFoundError: The selected catalog does not exist or is not a file.
    """
    catalog = Path(path).expanduser().resolve()
    if not catalog.is_file():
        raise FileNotFoundError(f"MIMIC data catalog is not a file: {catalog}")
    global DATA_CATALOG
    DATA_CATALOG = catalog


def _catalog_path() -> Path:
    if DATA_CATALOG is None:
        raise ValueError(
            "No MIMIC data catalog configured. Call configure_catalog(path) "
            "with your local schema-1 catalog before reading data."
        )
    return DATA_CATALOG


def read_catalog() -> dict[str, Any]:
    catalog = read_json(_catalog_path())
    if (
        catalog["schema_version"] != 1
        or catalog["published_seeds"] != list(PUBLISHED_SEEDS)
        or set(catalog["cohorts"]) != {str(seed) for seed in PUBLISHED_SEEDS}
    ):
        raise ValueError("Expected all published cohorts in the data catalog.")
    return catalog


def cohort_record(seed: int) -> dict[str, str]:
    if seed not in PUBLISHED_SEEDS or isinstance(seed, bool):
        raise ValueError("Use one published MIMIC seed: 17,43,44,91,95.")
    record = read_catalog()["cohorts"][str(seed)]
    catalog_dir = _catalog_path().parent
    data_dir, manifest = (
        (catalog_dir / record["data_dir"]).resolve(),
        (catalog_dir / record["data_manifest"]).resolve(),
    )
    if manifest != data_dir / "data_manifest.json":
        raise ValueError("Cohort manifest must be in its prepared data directory.")
    return {"data_dir": str(data_dir), "data_manifest": str(manifest)}


def read_manifest(seed: int) -> dict[str, Any]:
    record = cohort_record(seed)
    manifest = read_json(Path(record["data_manifest"]))
    if (
        manifest["schema_version"] != 1
        or manifest["seed"] != seed
        or manifest["horizons"] != HORIZONS
        or manifest["few_shot_fraction"] != 0.1
        or manifest["dimensions"]
        != {
            "covariate_dim": 25,
            "treatment_dim": 3,
            "outcome_dim": 2,
            "static_dim": 44,
            "history_length": 99,
        }
        or manifest.get("alignment_profile") != "official_release"
    ):
        raise ValueError(
            "Unsupported cohort, dimensions, or official cached-next-X history semantics."
        )
    return manifest


def load_group(
    data_dir: Path, manifest: Mapping[str, Any], group: str
) -> dict[str, np.ndarray]:
    root, arrays = Path(data_dir).resolve(), {}
    for key, record in manifest["array_groups"][group].items():
        path = (root / record["path"]).resolve()
        if not path.is_relative_to(root) or path.suffix != ".npy":
            raise ValueError(f"Invalid prepared array path: {group}/{key}.")
        value = np.load(path, mmap_mode="r", allow_pickle=False)
        if list(value.shape) != record["shape"] or str(value.dtype) != record["dtype"]:
            raise ValueError(f"Shape or dtype changed: {group}/{key}.")
        arrays[key] = value
    return arrays


class MimicDataset(Dataset[dict[str, torch.Tensor]]):
    """History cached X_(j+1)/A_(j-1)/Y_j, planned A_(j+h) for Y_(j+h+1)."""

    def __init__(
        self,
        arrays: Mapping[str, np.ndarray],
        *,
        horizons: int = HORIZONS,
        ssl_only: bool = False,
    ) -> None:
        if set(arrays) != set(FACTUAL_KEYS) or horizons != HORIZONS:
            raise ValueError("Expected canonical factual schema and eleven horizons.")
        self.arrays, self.horizons, self.ssl_only = dict(arrays), horizons, ssl_only
        dynamic, valid, static = (
            arrays["dynamic_history"],
            arrays["valid_mask"],
            arrays["static_features"],
        )
        if (
            dynamic.ndim != 3
            or dynamic.shape[-1] != 30
            or valid.shape != dynamic.shape[:2]
            or valid.dtype != np.bool_
            or not valid[:, 0].all()
            or np.any(valid[:, 1:] & ~valid[:, :-1])
            or static.shape != (len(dynamic), 44)
            or arrays["current_treatments"].shape != (*valid.shape, 3)
            or arrays["next_outcomes"].shape != (*valid.shape, 2)
        ):
            raise ValueError("Factual history, mask, plan, or static shape mismatch.")
        for key in ("dynamic_history", "current_treatments", "next_outcomes"):
            value = arrays[key]
            if (
                value.dtype != np.float32
                or not np.isfinite(value).all()
                or np.any(value[~valid] != 0)
            ):
                raise ValueError(
                    "Factual arrays must be finite float32 with zero padding."
                )
        if static.dtype != np.float32 or not np.isfinite(static).all():
            raise ValueError("Static features must be finite float32.")
        length = valid.shape[1]
        indices = np.arange(length)[:, None] + np.arange(horizons)[None, :]
        self.future_indices, self.future_in_range = (
            np.minimum(indices, length - 1),
            indices < length,
        )

    def __len__(self) -> int:
        return self.arrays["valid_mask"].shape[0]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        result = {
            name: torch.from_numpy(self.arrays[name][index].copy())
            for name in ("dynamic_history", "static_features", "valid_mask")
        }
        if self.ssl_only:
            return result
        mask = (
            self.arrays["valid_mask"][index][self.future_indices] & self.future_in_range
        )
        future = self.arrays["current_treatments"][index][self.future_indices].copy()
        targets = self.arrays["next_outcomes"][index][self.future_indices].copy()
        future[~mask], targets[~mask] = 0, 0
        result.update(
            future_treatments=torch.from_numpy(future),
            target=torch.from_numpy(targets),
            target_mask=torch.from_numpy(mask),
        )
        return result


@dataclass(frozen=True)
class DataBundle:
    """Prepared factual training and validation splits for one cohort."""

    datasets: dict[str, MimicDataset]

    def factual(self, split: str) -> MimicDataset:
        return self.datasets[split]

    def ssl(self, split: str) -> MimicDataset:
        return MimicDataset(self.datasets[split].arrays, ssl_only=True)


def load_data(seed: int) -> DataBundle:
    record, manifest = cohort_record(seed), read_manifest(seed)
    root = Path(record["data_dir"]).resolve()
    datasets = {
        name: MimicDataset(load_group(root, manifest, name)) for name in FACTUAL_SPLITS
    }
    for name, dataset in datasets.items():
        if len(dataset) != manifest["splits"][name]["count"]:
            raise ValueError(f"Factual count differs: {name}.")
    return DataBundle(datasets)


def load_mimic_counterfactual_base(*, seed: int, mode: str) -> dict[str, torch.Tensor]:
    if mode not in ("one_step", "sequential"):
        raise ValueError("Counterfactual mode must be one_step or sequential.")
    record, manifest = cohort_record(seed), read_manifest(seed)
    arrays = load_group(
        Path(record["data_dir"]), manifest, "counterfactual_base_" + mode
    )
    return {name: torch.from_numpy(value.copy()) for name, value in arrays.items()}


def iter_mimic_counterfactual_chunks(
    *, seed: int, mode: str, chunk_size: int = 1024
) -> Iterator[dict[str, torch.Tensor]]:
    if mode not in ("one_step", "sequential") or chunk_size < 1:
        raise ValueError("Require a counterfactual mode and positive chunk size.")
    record, manifest = cohort_record(seed), read_manifest(seed)
    arrays = load_group(Path(record["data_dir"]), manifest, "counterfactual_" + mode)
    for first in range(0, len(arrays["patient_index"]), chunk_size):
        chunk = {
            name: torch.from_numpy(value[first : first + chunk_size].copy())
            for name, value in arrays.items()
        }
        present = chunk["future_treatments"].shape[1]
        if present < HORIZONS:
            for name in ("future_treatments", "target_standardized", "target_mask"):
                value = chunk[name]
                padded = value.new_zeros((len(value), HORIZONS, *value.shape[2:]))
                padded[:, :present] = value
                chunk[name] = padded
        yield chunk
