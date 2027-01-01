"""Runtime helpers shared by the portable COSTAR evaluation tools."""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import random
import time
from typing import Any, Iterator

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, RandomSampler


def require(condition: bool, message: str) -> None:
    """Enforce a runtime invariant.

    Args:
        condition: Whether the invariant holds.
        message: Error message used when the invariant fails.

    Raises:
        RuntimeError: If condition is false.
    """
    if not condition:
        raise RuntimeError(message)


def read_json(path: Path) -> Any:
    """Read UTF-8 JSON, accepting an optional byte order mark.

    Args:
        path: JSON file to read.

    Returns:
        The decoded JSON value.
    """
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _replace_file(temporary: Path, path: Path) -> None:
    for attempt in range(30):
        try:
            os.replace(temporary, path)
            return
        except PermissionError as error:
            if (
                os.name != "nt"
                or getattr(error, "winerror", None) not in (5, 32, 33)
                or attempt == 29
            ):
                raise
            time.sleep(0.05)


def write_json(path: Path, value: Any) -> None:
    """Write finite JSON atomically, retrying transient Windows file locks.

    Args:
        path: Destination file; missing parent directories are created.
        value: JSON-serializable value without NaN or infinity.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    _replace_file(temporary, path)


def save_checkpoint(path: Path, value: Any) -> None:
    """Save a PyTorch checkpoint atomically with Windows file-lock retries.

    Args:
        path: Destination file; missing parent directories are created.
        value: Checkpoint payload accepted by torch.save.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    torch.save(value, temporary)
    _replace_file(temporary, path)


def tensor_state(module: nn.Module) -> dict[str, torch.Tensor]:
    """Copy a module's state tensors to detached CPU storage.

    Args:
        module: Module whose parameters and buffers are copied.

    Returns:
        State dictionary containing independent CPU tensor copies.
    """
    return {
        key: value.detach().cpu().clone() for key, value in module.state_dict().items()
    }


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch CPU and CUDA random generators.

    Args:
        seed: Seed shared by the random generators.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def numerical_environment() -> None:
    """Configure four CPU threads and deterministic PyTorch operations."""
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def loader(
    dataset: Any, batch_size: int, *, seed: int = 0, shuffle: bool = False
) -> DataLoader:
    """Build a loader with its own random generator and no dropped batches.

    Args:
        dataset: Dataset consumed by the loader.
        batch_size: Maximum samples in each batch.
        seed: Seed for the loader and optional shuffle sampler.
        shuffle: Whether to sample each epoch in a random order.

    Returns:
        A loader that reads data in the main process.
    """
    generator = torch.Generator().manual_seed(seed)
    sampler = RandomSampler(dataset, generator=generator) if shuffle else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        sampler=sampler,
        generator=generator,
        num_workers=0,
        drop_last=False,
        pin_memory=torch.cuda.is_available(),
    )


def move(batch: dict[str, torch.Tensor], device: str) -> dict[str, torch.Tensor]:
    """Move all tensors in a batch to a device.

    Args:
        batch: Mapping of batch field names to tensors.
        device: Destination device accepted by torch.Tensor.to.

    Returns:
        A new mapping containing the transferred tensors.
    """
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


@contextmanager
def evaluation(module: nn.Module) -> Iterator[None]:
    """Evaluate without gradients while preserving modes and PyTorch RNG state.

    Args:
        module: Module to evaluate; it must have at least one parameter.

    Yields:
        None while evaluation mode and disabled gradient tracking are active.

    Note:
        Restores each submodule's training flag and the PyTorch CPU RNG state.
        For CUDA modules, also preserves the current CUDA device's RNG state.
    """
    flags = {name: child.training for name, child in module.named_modules()}
    device = next(module.parameters()).device
    devices = [device] if device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices):
            module.eval()
            with torch.no_grad():
                yield
    finally:
        for name, child in module.named_modules():
            child.training = flags[name]
