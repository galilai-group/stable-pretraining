"""Golden numbers: every method's training trajectory is pinned.

For each method folder, the tiny instance from ``tests/methods/<name>/smoke.py``
takes two SGD steps on its training batch; the two losses and the sum of the
validation embedding are compared with ``golden.json``. A change that alters a
method's numerics, even slightly, fails here, so it must be deliberate.

A new method (or an intended numerical change) records its values with::

    python -m stable_pretraining.tests.methods.test_golden <name> [<name> ...]

and the updated ``golden.json`` is committed with the change. The values come
from CPU float32 with the locked dependencies (``uv.lock``) used in CI.
"""

from __future__ import annotations

import copy
import importlib
import json
import sys
from pathlib import Path

import pytest
import torch

from stable_pretraining.methods import _registry

pytestmark = pytest.mark.unit

GOLDEN = Path(__file__).with_name("golden.json")
PACKAGES = _registry.package_names()
RTOL = 1e-3
ATOL = 1e-5


def trajectory(package: str) -> dict:
    """Two SGD steps and one validation pass of the package's smoke instance."""
    smoke = importlib.import_module(f"stable_pretraining.tests.methods.{package}.smoke")
    torch.manual_seed(0)
    model = smoke.build().train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=0.05)
    losses = []
    for step in range(2):
        torch.manual_seed(step)
        out = model(copy.copy(smoke.make_batch("fit")), stage="fit")
        loss = out["loss"]
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    model.eval()
    torch.manual_seed(2)
    with torch.no_grad():
        out = model(copy.copy(smoke.make_batch("validate")), stage="validate")
    embedding = out["embedding"].detach().float()
    return {
        "losses": losses,
        "embedding_sum": float(embedding.sum()),
        "embedding_abs_sum": float(embedding.abs().sum()),
    }


def _load() -> dict:
    return json.loads(GOLDEN.read_text()) if GOLDEN.exists() else {}


@pytest.mark.parametrize("package", PACKAGES)
def test_golden_trajectory(package):
    golden = _load()
    if package not in golden:
        pytest.fail(
            f"no golden values for {package!r}: run "
            f"`python -m stable_pretraining.tests.methods.test_golden {package}` "
            "and commit golden.json"
        )
    got, expected = trajectory(package), golden[package]
    # Different CPUs (vector widths, BLAS kernels) round float32 differently;
    # 1e-3 is far below what any change to a method's computation produces.
    scale = expected["embedding_abs_sum"]
    checks = {
        "losses": (RTOL, ATOL),
        "embedding_abs_sum": (RTOL, ATOL),
        # A sum of signed terms can cancel to ~0: bound it by the term sizes.
        "embedding_sum": (0.0, RTOL * scale + ATOL),
    }
    for key, (rtol, atol) in checks.items():
        torch.testing.assert_close(
            torch.tensor(got[key], dtype=torch.float64),
            torch.tensor(expected[key], dtype=torch.float64),
            rtol=rtol,
            atol=atol,
            msg=f"{package} {key} changed: {got[key]} vs golden {expected[key]}",
        )


def test_golden_has_no_stale_entries():
    stale = sorted(set(_load()) - set(PACKAGES))
    assert not stale, f"golden.json lists methods that no longer exist: {stale}"


if __name__ == "__main__":  # pragma: no cover - maintenance entry point
    names = sys.argv[1:] or PACKAGES
    data = _load()
    for name in names:
        if name not in PACKAGES:
            raise SystemExit(f"unknown method package {name!r}")
        data[name] = trajectory(name)
        print(name, data[name])
    GOLDEN.write_text(json.dumps(dict(sorted(data.items())), indent=1) + "\n")
