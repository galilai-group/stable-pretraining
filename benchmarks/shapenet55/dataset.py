"""ShapeNet55 benchmark data with the official Point-JEPA splits."""

import zipfile
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import numpy as np
import torch
from filelock import FileLock
from requests import RequestException
from torch.utils.data import DataLoader

import stable_pretraining as spt
from benchmarks.utils import get_data_dir

# Use Google Drive link from Point-JEPA official repo to access ShapeNet55 and
# the train-test split in order to reproduce the paper.
_ARCHIVE_URL = (
    "https://drive.usercontent.google.com/download"
    "?id=1jUB5yD7DP97-EqqU2A9mmr61JpNwZBVK&export=download&confirm=t"
)
_INSTRUCTIONS_URL = (
    "https://github.com/Ayumu-J-S/Point-JEPA/blob/main/DATASETS.md#shapenet"
)
_SPLIT_URL = (
    "https://raw.githubusercontent.com/Ayumu-J-S/Point-JEPA/"
    "c36b51ca20a07f3fa3c75f6b9d3bc0e29b45401c/.metadata/ShapeNet55"
)
_MEMBER_DIR = "ShapeNet55/shapenet_pc"


def _download_archive(archive: Path) -> None:
    if archive.is_file():
        return
    # Drive can serve a confirmation page with HTTP 200. Keep it out of the cache.
    with TemporaryDirectory(dir=archive.parent) as staging:
        try:
            downloaded = spt.data.download(_ARCHIVE_URL, staging, backend=None)
            if not zipfile.is_zipfile(downloaded):
                raise ValueError("Google Drive returned a response that is not a ZIP")
        except (RequestException, ValueError) as exc:
            raise RuntimeError(
                f"Could not download ShapeNet55 from Google Drive ({_ARCHIVE_URL}): "
                f"{exc}. Download ShapeNet55.zip manually using {_INSTRUCTIONS_URL} "
                f"and place it at {archive}."
            ) from exc
        downloaded.replace(archive)


def _prepare_point_clouds(root: Path) -> Path:
    points_dir = root / _MEMBER_DIR
    if points_dir.is_dir():
        return points_dir
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "ShapeNet55.zip"
    with FileLock(f"{archive}.lock"):
        if points_dir.is_dir():
            return points_dir
        _download_archive(archive)
        # Other processes should only see the point cloud directory once extraction finishes.
        with (
            TemporaryDirectory(dir=root) as staging,
            zipfile.ZipFile(archive) as source,
        ):
            members = [
                name
                for name in source.namelist()
                if name.startswith(f"{_MEMBER_DIR}/") and name.endswith(".npy")
            ]
            source.extractall(staging, members)
            points_dir.parent.mkdir(parents=True, exist_ok=True)
            (Path(staging) / _MEMBER_DIR).rename(points_dir)
    return points_dir


class ShapeNet55(spt.data.Dataset):
    """Read individual ShapeNet55 point clouds from extracted NPY files.

    Args:
        split: Official Point-JEPA train or test split.
        root: Directory for the ZIP, extracted point clouds, and split manifests.
            Defaults to the benchmark data cache's `shapenet55` subdirectory.
        split_file: Local split manifest. By default, fetch the official manifest
            for `split` if it is missing from `root`.
        transform: Optional per-sample point-cloud transform.
    """

    def __init__(
        self,
        split: Literal["train", "test"] = "train",
        *,
        root: str | Path | None = None,
        split_file: str | Path | None = None,
        transform: Callable[[dict], dict] | None = None,
    ) -> None:
        super().__init__(transform=transform)
        root = get_data_dir("shapenet55") if root is None else Path(root)
        self.points_dir = _prepare_point_clouds(root)

        if split_file is None:
            split_file = root / f"{split}.txt"
            if not split_file.is_file():
                url = f"{_SPLIT_URL}/{split_file.name}"
                try:
                    spt.data.download(url, root, backend=None)
                except (RequestException, ValueError) as exc:
                    raise RuntimeError(
                        f"Could not download the ShapeNet55 {split} manifest ({url}): "
                        f"{exc}. Save the manifest at {split_file} or pass split_file."
                    ) from exc

        self.names = Path(split_file).read_text().split()
        if not self.names:
            raise ValueError(f"ShapeNet55 split manifest is empty: {split_file}")
        # A partial match would silently change the official split.
        available = {path.name for path in self.points_dir.iterdir()}
        missing = next((name for name in self.names if name not in available), None)
        if missing is not None:
            raise FileNotFoundError(
                f"ShapeNet55 manifest {split_file} lists {missing}, "
                f"which is missing from {self.points_dir}."
            )

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, index: int) -> dict:
        points = torch.from_numpy(np.load(self.points_dir / self.names[index])).float()
        return self.process_sample({"points": points, "sample_idx": index})


def build_dataloader(
    split: Literal["train", "test"] = "train",
    *,
    batch_size: int,
    num_workers: int = 0,
    num_points: int = 1024,
    root: str | Path | None = None,
    split_file: str | Path | None = None,
) -> DataLoader:
    """Build a ShapeNet55 loader with SPT's point-cloud preprocessing.

    Args:
        split: Official Point-JEPA train or test split.
        batch_size: Number of point clouds per batch.
        num_workers: Number of DataLoader workers.
        num_points: Number of XYZ points to keep per cloud.
        root: Optional cache directory override.
        split_file: Optional local split manifest override.

    Returns:
        Loader yielding batches with `points` and `sample_idx`.
    """
    training = split == "train"
    transform = spt.data.PointCloudTransform(num_points=num_points, training=training)
    return DataLoader(
        ShapeNet55(split, root=root, split_file=split_file),
        batch_size=batch_size,
        shuffle=training,
        drop_last=training,
        num_workers=num_workers,
        collate_fn=transform.collate,
    )
