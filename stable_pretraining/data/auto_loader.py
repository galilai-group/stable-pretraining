"""Fast defaults for the ``DataLoader`` arguments that the user did not set."""

import copy
import functools
import inspect
import io
import os
import pickle
import shutil
import types

import numpy as np

import torch
from loguru import logger as logging
from torch.utils.data import DataLoader, IterableDataset

MAX_TRAIN_WORKERS = 24
MAX_EVAL_WORKERS = 8


def record_passed_arguments() -> None:
    """Make every ``DataLoader`` remember which arguments it was given.

    ``DataLoader(ds)`` and ``DataLoader(ds, num_workers=0)`` are otherwise the same
    object, while only the first one may be tuned. Nothing else changes.
    """
    original = DataLoader.__init__
    if getattr(original, "_spt_records", False):
        return
    signature = inspect.signature(original)

    @functools.wraps(original)
    def __init__(self, *args, **kwargs):
        original(self, *args, **kwargs)
        passed = set(signature.bind(self, *args, **kwargs).arguments)
        object.__setattr__(self, "_spt_passed", frozenset(passed))

    __init__._spt_records = True
    DataLoader.__init__ = __init__


_cpus_at_start = None


def remember_cpus() -> None:
    """Note which CPUs this process may use, before any communication between GPUs."""
    global _cpus_at_start
    if hasattr(os, "sched_getaffinity"):  # Linux
        _cpus_at_start = os.sched_getaffinity(0)


def restore_cpus() -> None:
    """Give back the CPUs that NCCL took from this process.

    When GPUs first communicate, NCCL can leave the calling thread only the CPUs close to
    its GPU, for instance 4 out of 24. Data workers inherit that.
    """
    from .._config import get_config

    if _cpus_at_start is None or not get_config().auto_speedup:
        return
    if not torch.distributed.is_initialized():
        return
    left = os.sched_getaffinity(0)
    if not left < _cpus_at_start:
        return
    try:
        os.sched_setaffinity(0, _cpus_at_start)
    except OSError as error:
        logging.warning(f"Data workers can use only {len(left)} CPUs: {error}")
        return
    logging.info(
        f"  CPUs: {len(_cpus_at_start)} for the data workers, as before NCCL left {len(left)}"
    )


def _cpus_per_process(num_devices: int) -> int:
    """CPUs that this training process may use, out of those of the node."""
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:  # macOS, Windows
        cpus = os.cpu_count() or 1
    per_task = int(os.environ.get("SLURM_CPUS_PER_TASK", 0))
    tasks = ("SLURM_NTASKS_PER_NODE", "SLURM_NTASKS")
    if num_devices > 1 and any(int(os.environ.get(k) or 1) > 1 for k in tasks):
        if cpus <= per_task:
            return cpus  # Slurm already gave each process its own CPUs
    return max(1, cpus // max(1, num_devices))


class _ForkCheck(pickle.Pickler):
    """Walk through a dataset, raising at what forked processes cannot share.

    Open files, HDF5 handles, database connections and locks do not pickle. Sharing
    them between workers can return wrong data without any error.
    """

    FORK_UNSAFE = {"lance", "h5py", "lmdb", "sqlite3", "decord"}

    def reducer_override(self, obj):
        if type(obj).__module__.split(".")[0] in self.FORK_UNSAFE:
            raise TypeError(f"{type(obj).__name__} objects are not fork-safe")
        if isinstance(obj, types.FunctionType):  # lambdas are fine, look inside
            cells = [c.cell_contents for c in obj.__closure__ or ()]
            return tuple, ((cells, obj.__defaults__),)
        if isinstance(obj, type) and obj.__module__ == "builtins":
            return NotImplemented
        if isinstance(obj, (type, types.ModuleType, torch.Tensor, np.ndarray)):
            return int, ()
        return NotImplemented


class _Discard(io.RawIOBase):
    def write(self, data):
        return len(data)


def _workers_work(loader: DataLoader) -> bool:
    """Load one sample in a worker process, without touching this process."""
    rng = torch.get_rng_state()
    try:
        _ForkCheck(_Discard()).dump((loader.dataset, loader.collate_fn))
        probe = DataLoader(
            loader.dataset,
            sampler=[0],
            batch_size=1,
            collate_fn=loader.collate_fn,
            num_workers=1,
            timeout=120,
            worker_init_fn=loader.worker_init_fn,
        )
        for _ in probe:
            pass
        return True
    except Exception as error:
        reason = (str(error).strip() or type(error).__name__).splitlines()[-1]
        logging.warning(
            "! loading data in the training process (slower), as workers are not "
            f"safe with this dataset: {reason}. Pass num_workers to choose."
        )
        return False
    finally:
        torch.set_rng_state(rng)


def tune_loader(loader: DataLoader, num_devices: int = 1, train: bool = True):
    """Choose the workers and memory pinning of ``loader``.

    Only arguments that the user left out are set: ``num_workers=0`` stays 0. Workers
    are used only when they are known to be safe (a map-style dataset, forked
    processes, enough shared memory) and after one of them loaded a sample.

    Args:
        loader: The loader to tune.
        num_devices: Training processes that share the CPUs of this node.
        train: Whether the loader feeds training; evaluation gets fewer workers.

    Returns:
        ``loader`` if nothing was left to choose, else a tuned copy. ``loader`` itself is
        never changed: if it is used for training and for validation, each needs its own
        workers, or one would restart the other.
    """
    from .._config import get_config

    passed = getattr(loader, "_spt_passed", None)
    if passed is None or not get_config().auto_speedup:
        return loader
    workers, reason = _choose_workers(loader, passed, num_devices, train)
    pin = "pin_memory" not in passed and torch.cuda.is_available()
    if workers or pin:
        loader = copy.copy(loader)
        object.__setattr__(loader, "_iterator", None)
        loader.pin_memory = loader.pin_memory or pin
    if workers:
        loader.num_workers = workers
        loader.prefetch_factor = 2
        if "persistent_workers" not in passed:
            # PyTorch forbids changing this one, but only reads it when iterating.
            object.__setattr__(loader, "persistent_workers", True)
    logging.info(
        f"  {'train' if train else 'eval'} loader: {loader.num_workers} workers "
        f"({reason}), pin_memory={loader.pin_memory}"
    )
    return loader


def _choose_workers(loader, passed, num_devices, train):
    """Return the workers to use (0: do not change the loader) and the reason."""
    if "num_workers" in passed:
        return 0, "your choice"
    if passed & {"multiprocessing_context", "timeout"}:
        return 0, "default, as you configured multiprocessing"
    if isinstance(loader.dataset, IterableDataset):
        return 0, "default, as workers can duplicate the samples of an IterableDataset"
    if torch.multiprocessing.get_start_method() != "fork":
        return 0, "default, as processes are not forked here"
    # Leave CPUs to the training process, which has to keep the GPU busy.
    cpus = _cpus_per_process(num_devices)
    workers = min(
        cpus - min(2, cpus // 4), MAX_TRAIN_WORKERS if train else MAX_EVAL_WORKERS
    )
    try:
        workers = min(workers, len(loader))
        shared = shutil.disk_usage("/dev/shm").free
    except (TypeError, NotImplementedError, OSError) as error:
        return 0, f"default, {error}"
    if workers < 2:
        return 0, f"default, for {cpus} CPUs and {len(loader)} batches"
    if shared < 2**30:
        return 0, "default, as /dev/shm has less than 1 GB free"
    if not _workers_work(loader):
        return 0, "default, see the warning above"
    return workers, f"automatic, from {cpus} CPUs per device"
