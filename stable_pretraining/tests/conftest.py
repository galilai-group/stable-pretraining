"""Pytest configuration and shared fixtures."""

import copy
import shutil
from pathlib import Path

import pytest
import torch

from stable_pretraining._config import get_config
from stable_pretraining.utils.tpu import is_tpu_available

# Snapshot of the global spt config before any test module is imported.
_PRISTINE_SPT_CONFIG = copy.deepcopy(vars(get_config()))

# If the first backward of a process comes after a ``torch.compile``, forked children
# can no longer train, even on CPU. Tests that fork must not depend on the test order.
if not torch.cuda.is_available():
    torch.ones(1, requires_grad=True).sum().backward()


def pytest_configure(config):
    """Configure pytest with custom markers."""
    config.addinivalue_line("markers", "unit: Unit tests (fast, no GPU required)")
    config.addinivalue_line(
        "markers", "integration: Integration tests (slow, may require GPU)"
    )
    config.addinivalue_line("markers", "gpu: Tests that require GPU")
    config.addinivalue_line("markers", "slow: Tests that take a long time to run")
    config.addinivalue_line(
        "markers", "download: Tests that download data from the internet"
    )
    config.addinivalue_line(
        "markers",
        "regression: Regression tests (all methods, fake data, CPU-only, checks registry)",
    )
    config.addinivalue_line(
        "markers",
        "ddp: Multi-GPU DDP tests (requires srun with >=2 GPUs)",
    )
    config.addinivalue_line(
        "markers", "tpu: Tests that require a Google TPU (torch_tpu)"
    )


def _cuda_usable() -> bool:
    """Return True iff CUDA is reported available and an allocation succeeds.

    Plain ``torch.cuda.is_available()`` is True even when the GPU is
    over-subscribed (returns ``cudaErrorDevicesUnavailable`` on the first
    allocation), which makes ``skipif(not is_available())`` produce flaky
    failures on contended nodes — this helper avoids that.
    """
    if not torch.cuda.is_available():
        return False
    try:
        torch.empty(1, device="cuda")
        torch.cuda.synchronize()
        return True
    except Exception:  # noqa: BLE001 — any CUDA-side error means unusable
        return False


def pytest_collection_modifyitems(config, items):
    """Auto-skip tests based on markers."""
    skip_gpu = pytest.mark.skip(reason="GPU not usable (unavailable or busy)")
    skip_ddp = pytest.mark.skip(reason="DDP requires >=2 GPUs (use srun --gpus=N)")
    skip_tpu = pytest.mark.skip(reason="TPU not available (needs torch_tpu)")
    cuda_ok = _cuda_usable()
    tpu_ok = is_tpu_available()
    for item in items:
        if "ddp" in item.keywords and torch.cuda.device_count() < 2:
            item.add_marker(skip_ddp)
        elif "gpu" in item.keywords and not cuda_ok:
            item.add_marker(skip_gpu)
        elif "tpu" in item.keywords and not tpu_ok:
            item.add_marker(skip_tpu)


@pytest.fixture
def device():
    """Fixture to get appropriate device for tests."""
    import os

    if torch.cuda.is_available() and not os.environ.get("FORCE_CPU"):
        return torch.device("cuda")
    return torch.device("cpu")


@pytest.fixture
def mock_batch(device):
    """Create a mock batch of data."""
    batch_size = 4
    return {
        "image": torch.randn(batch_size, 3, 224, 224, device=device),
        "label": torch.randint(0, 10, (batch_size,), device=device),
        "index": torch.arange(batch_size, device=device),
    }


@pytest.fixture(scope="session")
def temp_dir(tmp_path_factory):
    """Create a temporary directory for test outputs."""
    return tmp_path_factory.mktemp("test_outputs")


@pytest.fixture(autouse=True)
def _reset_performance_fallback_tracking():
    from stable_pretraining.data.pipeline._fallbacks import reset_fallbacks

    reset_fallbacks()
    try:
        from stable_datasets.core.fallbacks import reset_fallbacks as _sds_reset

        _sds_reset()
    except ImportError:
        pass
    yield
    reset_fallbacks()
    try:
        from stable_datasets.core.fallbacks import reset_fallbacks as _sds_reset

        _sds_reset()
    except ImportError:
        pass


@pytest.fixture(autouse=True)
def _isolate_spt_config(tmp_path):
    """Point spt ``cache_dir`` at a fresh tmp folder for every test.

    No more server lifecycle to manage — the registry is purely
    filesystem-backed, so isolation just means pointing the cache at
    a scratch dir.  The ``_scanner``'s in-process TTL is invalidated
    too so successive tests never see each other's scans.

    Every other ``spt.set`` option is reset to its value at session start
    before and after each test, so a test (or a benchmark script it runs)
    that calls e.g. ``spt.set(requeue_checkpoint=False)`` cannot change the
    behaviour of later tests.
    """
    from stable_pretraining._config import get_config
    from stable_pretraining.registry import _scanner

    cfg = get_config()
    vars(cfg).update(copy.deepcopy(_PRISTINE_SPT_CONFIG))
    cfg._cache_dir = str(tmp_path)
    _scanner.invalidate_ttl()

    yield

    _scanner.invalidate_ttl()
    vars(cfg).update(copy.deepcopy(_PRISTINE_SPT_CONFIG))
    # Clean up empty outputs/ dir that Hydra creates when cache_dir is None
    outputs = Path("outputs")
    if outputs.is_dir():
        shutil.rmtree(outputs, ignore_errors=True)
