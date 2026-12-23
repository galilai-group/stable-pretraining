"""Read the official COSTAR MIMIC-III cohorts from the published archive.

Data: https://zenodo.org/record/8412226/files/all_needed_data.tar.gz

The cohorts are gzip-compressed pickles. They are decoded by a restricted
unpickler that only rebuilds passive records and memory-mapped arrays.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from contextlib import ExitStack
import gc
import gzip
import math
import mmap
import os
from pathlib import Path
import pickle
import shutil
import struct
import tarfile
import tempfile
from typing import Any

import numpy as np


OFFICIAL_PREFIX = (
    "multirun/230814_mimicsyn_all_data/"
    "mimic3_synthetic_age_domain_0-3_all/CRN_NONCAUSAL_TROFF"
)


def require(condition: bool, message: str) -> None:
    """Reject incompatible official data before training."""
    if not condition:
        raise ValueError(message)


class PassiveRecord:
    """Retain stored attributes without running the original class."""

    def __new__(cls, *args: Any, **kwargs: Any) -> PassiveRecord:
        return object.__new__(cls)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._constructor_args = args

    def __setstate__(self, state: Any) -> None:
        for part in state if isinstance(state, tuple) else (state,):
            if isinstance(part, dict):
                self.__dict__.update(part)


class DiskBytes:
    """Refer to an array payload without copying its bytes."""

    def __init__(self, mapping: mmap.mmap, offset: int, length: int) -> None:
        self.mapping, self.offset, self.length = mapping, offset, length


class ArrayRecord:
    """Reconstruct NumPy storage as numeric views or passive object arrays."""

    def __setstate__(self, state: Any) -> None:
        if not isinstance(state, tuple) or len(state) != 5:
            raise pickle.UnpicklingError("Unsupported NumPy array state.")
        version, shape, dtype, fortran, raw = state
        dtype = np.dtype(dtype)
        if version not in (0, 1) or not isinstance(shape, tuple):
            raise pickle.UnpicklingError("Unsupported NumPy array format.")
        if any(not isinstance(size, int) or size < 0 for size in shape):
            raise pickle.UnpicklingError("Invalid NumPy array shape.")
        count, order = math.prod(shape), "F" if fortran else "C"
        if isinstance(raw, list) and dtype.hasobject:
            if count != len(raw):
                raise pickle.UnpicklingError("Object array size mismatch.")
            self.array = np.empty(shape, dtype=dtype, order=order)
            for index, value in enumerate(raw):
                self.array.flat[index] = value
        elif isinstance(raw, (DiskBytes, bytes)) and not dtype.hasobject:
            size = raw.length if isinstance(raw, DiskBytes) else len(raw)
            if count * dtype.itemsize != size:
                raise pickle.UnpicklingError("Numeric array size mismatch.")
            self.array = (
                np.ndarray(shape, dtype, raw.mapping, raw.offset, order=order)
                if isinstance(raw, DiskBytes)
                else np.frombuffer(raw, dtype=dtype).reshape(shape, order=order)
            )
        else:
            raise pickle.UnpicklingError("Unsupported NumPy array storage.")


def _new_array(*args: Any) -> ArrayRecord:
    return ArrayRecord()


def _new_index(cls: type[PassiveRecord], state: Any) -> PassiveRecord:
    index = cls()
    index.__setstate__(state)
    return index


class DataUnpickler(pickle._Unpickler):
    """Use local passive objects and map large pickle byte payloads."""

    dispatch = pickle._Unpickler.dispatch.copy()

    def __init__(self, stream: Any, mapping: mmap.mmap) -> None:
        super().__init__(stream)
        self.stream, self.mapping = stream, mapping

    def find_class(self, module: str, name: str) -> Any:
        constructors = {
            ("builtins", "dict"): dict,
            ("builtins", "int"): int,
            ("builtins", "list"): list,
            ("builtins", "slice"): slice,
            ("collections", "defaultdict"): defaultdict,
            ("numpy", "dtype"): np.dtype,
            ("numpy", "ndarray"): np.ndarray,
            ("numpy.core.multiarray", "_reconstruct"): _new_array,
            ("numpy._core.multiarray", "_reconstruct"): _new_array,
            ("pandas.core.indexes.base", "_new_Index"): _new_index,
            ("typing", "Any"): Any,
        }
        if (module, name) in constructors:
            return constructors[module, name]
        if module.startswith(("src.", "pandas.", "sklearn.", "omegaconf.")):
            return PassiveRecord
        raise pickle.UnpicklingError(f"Unsupported saved global: {module}.{name}")

    def get_extension(self, code: int) -> None:
        raise pickle.UnpicklingError("Pickle extensions are not supported.")

    def _payload(self, size: int) -> None:
        if size < 1024 * 1024:
            self.append(self.read(size))
            return
        frame = self._unframer.current_frame
        if frame is not None:
            if frame.tell() != len(frame.getbuffer()):
                raise pickle.UnpicklingError("Large payload inside a pickle frame.")
            self._unframer.current_frame = None
        offset = self.stream.tell()
        if offset + size > len(self.mapping):
            raise pickle.UnpicklingError("Array payload exceeds the cache file.")
        self.stream.seek(size, os.SEEK_CUR)
        self.append(DiskBytes(self.mapping, offset, size))

    def load_binbytes(self) -> None:
        self._payload(struct.unpack("<I", self.read(4))[0])

    def load_binbytes8(self) -> None:
        self._payload(struct.unpack("<Q", self.read(8))[0])

    dispatch[pickle.BINBYTES[0]] = load_binbytes
    dispatch[pickle.BINBYTES8[0]] = load_binbytes8


def _hydrate(value: Any, seen: dict[int, Any]) -> Any:
    identity = id(value)
    if identity in seen:
        return seen[identity]
    if isinstance(value, ArrayRecord):
        seen[identity] = value.array
        return value.array
    seen[identity] = value
    if isinstance(value, PassiveRecord):
        for key, item in list(vars(value).items()):
            vars(value)[key] = _hydrate(item, seen)
    elif isinstance(value, dict):
        for key, item in list(value.items()):
            value[key] = _hydrate(item, seen)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            value[index] = _hydrate(item, seen)
    elif isinstance(value, tuple):
        value = tuple(_hydrate(item, seen) for item in value)
        seen[identity] = value
    return value


def load_collection(raw_path: Path, convert: Callable[[Any], None]) -> None:
    """Call a converter that writes its outputs without retaining cache views."""
    with raw_path.open("rb") as stream:
        mapping = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        loader, collection = None, None
        try:
            loader = DataUnpickler(stream, mapping)
            collection = _hydrate(loader.load(), {})
            if stream.read(1):
                raise pickle.UnpicklingError("Trailing bytes after the saved data.")
            convert(collection)
        finally:
            collection, loader = None, None
            gc.collect()
            mapping.close()


def _factual_arrays(
    raw: dict, mean: np.ndarray, std: np.ndarray, indices: np.ndarray | None = None
) -> dict[str, np.ndarray]:
    """Retain official input alignment and standardize outcomes using source statistics."""
    keys = (
        "active_entries",
        "vitals",
        "prev_treatments",
        "prev_unscaled_outputs",
        "current_treatments",
        "unscaled_outputs",
        "static_features",
    )
    data = {key: raw[key] if indices is None else raw[key][indices] for key in keys}
    active = data["active_entries"]
    require(active.shape[1:] == (99, 1), "Expected masks [N,99,1].")
    valid = active[..., 0].astype(bool)
    count = len(valid)
    require(
        count > 0
        and np.isin(active, (0, 1)).all()
        and valid[:, 0].all()
        and not np.any(valid[:, 1:] & ~valid[:, :-1]),
        "Each patient needs a nonempty valid prefix.",
    )
    dimensions = (25, 3, 2, 3, 2)
    require(
        all(
            data[key].shape == (count, 99, width)
            for key, width in zip(keys[1:6], dimensions, strict=True)
        )
        and data["static_features"].shape == (count, 44),
        "Unexpected MIMIC feature dimensions.",
    )
    previous = (data["prev_unscaled_outputs"] - mean) / std
    history = np.concatenate((data["vitals"], data["prev_treatments"], previous), -1)
    arrays = {
        "dynamic_history": history.astype(np.float32),
        "static_features": data["static_features"].astype(np.float32),
        "valid_mask": valid,
        "current_treatments": data["current_treatments"].astype(np.float32),
        "next_outcomes": ((data["unscaled_outputs"] - mean) / std).astype(np.float32),
    }
    for key in ("dynamic_history", "current_treatments", "next_outcomes"):
        arrays[key][~valid] = 0
    require(
        all(np.isfinite(value).all() for value in arrays.values()),
        "Nonfinite observed values.",
    )
    return arrays


def read_archive_collection(
    source: Path, work_dir: Path, seed: int, convert: Callable[[Any], None]
) -> None:
    """Read one official cohort from the archive through a converter callback.

    Args:
        source: Official archive or its extracted directory.
        work_dir: Existing directory for the temporary decompressed pickle.
        seed: Published cohort to read.
        convert: Handler that consumes the passive dataset without retaining views.
    """
    source = source.expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(source)
    member_name = f"{OFFICIAL_PREFIX}/{seed}/data/dataset_collection.pt"

    with ExitStack() as stack:
        if source.is_dir():
            stream = stack.enter_context((source / member_name).open("rb"))
        else:
            archive = stack.enter_context(tarfile.open(source, "r|gz"))
            member = next(
                (
                    item
                    for item in archive
                    if item.name.removeprefix("./") == member_name
                ),
                None,
            )
            if member is None or not member.isfile():
                raise FileNotFoundError(f"Missing regular cohort file: {member_name}")
            stream = stack.enter_context(archive.extractfile(member))
        print(f"Preparing seed {seed}...", flush=True)
        # Each .pt is a gzip pickle, with individual array payloads over 2 GB.
        temporary = stack.enter_context(
            tempfile.TemporaryDirectory(prefix="raw-", dir=work_dir)
        )
        raw = Path(temporary) / "dataset.pkl"
        with gzip.GzipFile(fileobj=stream) as decoded, raw.open("xb") as target:
            shutil.copyfileobj(decoded, target, length=8 * 1024 * 1024)
        load_collection(raw, convert)
