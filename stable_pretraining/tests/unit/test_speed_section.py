"""The ``Speed`` section of the log says what is compiled, or why nothing is."""

from types import SimpleNamespace

import pytest
import torch
from loguru import logger

import stable_pretraining as spt
from stable_pretraining.manager import Manager

pytestmark = pytest.mark.unit


class Block(torch.nn.Module):
    """A residual layer."""

    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(4, 4)

    def forward(self, x):
        return x + self.layer(x)


@pytest.fixture(autouse=True)
def matmul_precision():
    """Start from PyTorch's default and restore the setting afterwards."""
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(previous)


def run(
    monkeypatch,
    enabled=True,
    device="cuda",
    strategy="DDPStrategy",
    compile=None,
    **trainer,
):
    """Return the logged lines and whether the model was compiled."""
    monkeypatch.setattr(spt.get_config(), "_auto_speedup", enabled)
    options = {
        "max_steps": -1,
        "max_epochs": 100,
        "limit_train_batches": 1.0,
        "fast_dev_run": False,
        "precision": "bf16-mixed",
        **trainer,
    }
    manager = Manager.__new__(Manager)
    manager.compile = compile
    manager._trainer = SimpleNamespace(
        strategy=type(strategy, (), {"root_device": torch.device(device)})(),
        **options,
    )
    model = torch.nn.Sequential(Block(), Block())
    manager._instantiated_module = model
    messages = []
    sink = logger.add(messages.append, level="INFO", format="{message}")
    manager._setup_speed()
    logger.remove(sink)
    return "".join(messages), model[0]._compiled_call_impl is not None


def test_model_is_compiled_by_default(monkeypatch):
    text, compiled = run(monkeypatch)
    assert compiled
    assert "compile: 2 Block" in text


@pytest.mark.parametrize(
    "options, reason",
    [
        ({"enabled": False}, "auto_speedup=False"),
        ({"compile": False}, "you passed compile=False"),
        ({"compile": True}, "the whole module is compiled instead"),
        ({"device": "cpu"}, "not on cpu"),
        ({"strategy": "FSDPStrategy"}, "not supported with FSDPStrategy"),
        ({"max_steps": 100}, "shorter than 500 steps"),
        ({"limit_train_batches": 10, "max_epochs": 3}, "shorter than 500 steps"),
        ({"fast_dev_run": 1}, "shorter than 500 steps"),
    ],
)
def test_reason_not_to_compile_is_logged(monkeypatch, options, reason):
    text, compiled = run(monkeypatch, **options)
    assert not compiled
    assert "compile blocks: off, " in text and reason in text


@pytest.mark.parametrize(
    "options, before, after",
    [
        ({}, "highest", "high"),
        ({}, "medium", "medium"),
        ({"enabled": False}, "highest", "highest"),
        ({"device": "cpu"}, "highest", "highest"),
    ],
)
def test_tf32_is_automatic_on_cuda_only(monkeypatch, options, before, after):
    torch.set_float32_matmul_precision(before)
    text, _ = run(monkeypatch, **options)
    assert torch.get_float32_matmul_precision() == after
    assert ("TF32 (automatic)" in text) is (before != after)
