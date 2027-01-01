"""bf16 is chosen only if the user chose nothing, and dropped if it breaks."""

from types import SimpleNamespace

import lightning as pl
import pytest
import torch
from loguru import logger

import stable_pretraining as spt
from stable_pretraining.utils import auto_precision
from stable_pretraining.utils.auto_precision import (
    forward_or_fall_back,
    set_precision,
    why_not_bf16,
)

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def fake_cuda(monkeypatch):
    auto_precision.record_trainer_arguments()
    monkeypatch.setattr(spt.get_config(), "_auto_speedup", True)
    monkeypatch.delenv("PL_TRAINER_PRECISION", raising=False)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda **kwargs: True)


def trainer_on(device, **kwargs):
    trainer = pl.Trainer(accelerator="cpu", devices=1, logger=False, **kwargs)
    strategy = trainer.strategy
    strategy.__class__ = type(
        type(strategy).__name__,
        (type(strategy),),
        {"root_device": torch.device(device)},
    )
    return trainer


def test_bf16_when_nothing_was_chosen():
    trainer = trainer_on("cuda")
    assert why_not_bf16(trainer) is None
    set_precision(trainer, bf16=True)
    assert trainer.precision == "bf16-mixed"
    set_precision(trainer, bf16=False)
    assert trainer.precision == "32-true"


@pytest.mark.parametrize("precision", ["32-true", 32, "64-true", "bf16-mixed"])
def test_explicit_precision_is_kept(precision):
    assert why_not_bf16(trainer_on("cuda", precision=precision)) == "your choice"


def test_other_reasons_to_keep_the_precision(monkeypatch):
    assert "only automatic on CUDA" in why_not_bf16(trainer_on("cpu"))
    trainer = trainer_on("cuda")
    monkeypatch.setenv("PL_TRAINER_PRECISION", "32-true")
    assert why_not_bf16(trainer) == "your choice"
    monkeypatch.delenv("PL_TRAINER_PRECISION")
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda **kwargs: False)
    assert "no bf16" in why_not_bf16(trainer)
    spt.set(auto_speedup=False)
    assert "auto_speedup" in why_not_bf16(trainer)
    del trainer._spt_passed
    spt.set(auto_speedup=True)
    assert "before stable_pretraining" in why_not_bf16(trainer)


def run(forward, auto=True):
    trainer = SimpleNamespace(_spt_auto_bf16=auto, strategy=SimpleNamespace())
    messages = []
    sink = logger.add(messages.append, level="WARNING", format="{message}")
    try:
        return (
            forward_or_fall_back(forward, trainer, {"x": 1}, "fit"),
            trainer,
            messages,
        )
    finally:
        logger.remove(sink)


def test_unsupported_operation_continues_in_float32():
    seen = []

    def forward(batch, stage):
        seen.append(dict(batch))
        batch["added"] = True
        if len(seen) == 1:
            raise RuntimeError('"cholesky" not implemented for BFloat16')
        return {"loss": 1.0}

    state, trainer, messages = run(forward)
    assert state == {"loss": 1.0}
    assert seen == [{"x": 1}, {"x": 1}], "the second try must get the original batch"
    assert trainer._spt_auto_bf16 is False
    assert trainer.strategy.precision_plugin.precision == "32-true"
    assert len(messages) == 1 and "cholesky" in messages[0]


def test_other_errors_are_raised():
    def forward(batch, stage):
        raise ValueError("a bug in the model")

    with pytest.raises(ValueError, match="a bug in the model"):
        run(forward)


def test_no_second_try_if_bf16_was_chosen_or_memory_ran_out():
    calls = []

    def forward(batch, stage):
        calls.append(1)
        raise torch.cuda.OutOfMemoryError("full")

    for auto in (True, False):
        calls.clear()
        with pytest.raises(torch.cuda.OutOfMemoryError):
            run(forward, auto)
        assert len(calls) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("breaks", [False, True])
def test_whole_run_on_cuda(tmp_path, monkeypatch, breaks):
    monkeypatch.setattr(spt.get_config(), "_cache_dir", str(tmp_path))
    dtypes = []

    def forward(self, batch, stage):
        x = self.net(batch["x"])
        dtypes.append(x.dtype)
        if breaks:
            torch.linalg.cholesky(
                x.T @ x + torch.eye(4, device=x.device, dtype=x.dtype)
            )
        return {"loss": x.square().mean()}

    optim = {"optimizer": {"type": "AdamW", "lr": 1e-3}}
    module = spt.Module(forward=forward, net=torch.nn.Linear(4, 4), optim=optim)
    data = [{"x": torch.randn(4)} for _ in range(16)]
    train = torch.utils.data.DataLoader(data, batch_size=4)
    trainer = pl.Trainer(
        max_epochs=2, limit_val_batches=0, logger=False, enable_checkpointing=False
    )
    spt.Manager(trainer=trainer, module=module, data=spt.data.DataModule(train=train))()
    assert trainer.global_step == 8
    assert dtypes[0] == torch.bfloat16
    assert dtypes[-1] == (torch.float32 if breaks else torch.bfloat16)
    assert trainer.precision == ("32-true" if breaks else "bf16-mixed")
