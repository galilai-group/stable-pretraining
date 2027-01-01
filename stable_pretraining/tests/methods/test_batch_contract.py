"""How every method must treat the samples of a batch.

A method can have the right shapes and a finite loss and still mix up samples, for
example by lining up one sample with the target of another. These tests run on every
package discovered in ``stable_pretraining/methods``, on the tiny models of
``tests/methods/<name>/smoke.py``, so a new method is checked without extra code.
"""

from __future__ import annotations

import copy
import importlib

import lightning.pytorch as pl
import pytest
import torch

from stable_pretraining.methods import _registry

pytestmark = pytest.mark.unit

PACKAGES = _registry.package_names()

# The training loss of these methods draws masks, crops or start points per position
# in the batch, so it changes with the order of the samples.
RANDOM_PER_SAMPLE = {
    "beit",
    "capi",
    "cmae",
    "costar",
    "cross_mae",
    "data2vec",
    "dinov2",
    "flip",
    "ibot",
    "jem",
    "mae",
    "maskfeat",
    "mim_refiner",
    "msn",
    "pmsn",
    "point_jepa",
    "simdinov2",
    "simmim",
    "ts2vec",
}

# DINO needs views of one size in eval mode, the other two need an "images" entry.
NO_TRAINING_BATCH_IN_EVAL = {"dino", "lejepa", "visreg"}

# These only choose the next random projections of the loss.
PROJECTION_COUNTERS = ("sigreg.global_step", "subjepa_loss.projection_step")


def _smoke(package: str):
    return importlib.import_module(f"stable_pretraining.tests.methods.{package}.smoke")


def _run(model, batch, stage, seed=0):
    torch.manual_seed(seed)
    return model(copy.copy(batch), stage=stage)


def _rows(value, index, size: int):
    """Take the samples ``index`` of every tensor in a (nested) batch of ``size``."""
    if isinstance(value, torch.Tensor):
        return value[index] if value.ndim and len(value) == size else value
    if isinstance(value, dict):
        return {k: _rows(v, index, size) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_rows(v, index, size) for v in value)
    return value


def _without_dropout(model):
    for module in model.modules():
        for name in ("p", "drop_prob"):
            if "Drop" in type(module).__name__ and hasattr(module, name):
                setattr(module, name, 0.0)
    return model


def _assert_finite_step(model, batch):
    loss = _run(model, batch, "fit")["loss"]
    assert torch.isfinite(loss), loss
    model.zero_grad(set_to_none=True)
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is None or torch.isfinite(param.grad).all(), name


@pytest.mark.parametrize("package", PACKAGES)
def test_embeddings_do_not_depend_on_the_batch(package):
    """A sample has the same embedding alone and next to other samples."""
    if package == "point_jepa":
        pytest.skip("groups points around random centers, also in eval mode")
    smoke = _smoke(package)
    model, batch = smoke.build().eval(), smoke.make_batch("validate")
    with torch.no_grad():
        together = _run(model, batch, "validate")["embedding"]
        assert len(together) == smoke.B, "one embedding per sample"
        alone = [
            _run(model, _rows(batch, slice(i, i + 1), smoke.B), "validate")["embedding"]
            for i in range(smoke.B)
        ]
    torch.testing.assert_close(torch.cat(alone), together, rtol=1e-4, atol=1e-5)
    assert not torch.allclose(together[0], together[1]), "samples look the same"


@pytest.mark.parametrize("package", PACKAGES)
def test_loss_does_not_depend_on_the_order_of_samples(package):
    """Moving whole samples (all views, labels, ...) keeps the training loss."""
    if package in RANDOM_PER_SAMPLE:
        pytest.skip("draws random numbers per sample")
    smoke = _smoke(package)
    model, batch = _without_dropout(smoke.build().train()), smoke.make_batch("fit")
    order = torch.arange(smoke.B).roll(1)
    expected = _run(copy.deepcopy(model), batch, "fit")["loss"]
    actual = _run(model, _rows(batch, order, smoke.B), "fit")["loss"]
    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize("package", PACKAGES)
def test_smaller_last_batch(package):
    """An epoch often ends with a smaller batch; the steps after it must work too."""
    smoke = _smoke(package)
    model, batch = smoke.build().train(), smoke.make_batch("fit")
    full = 2 * smoke.B
    for size in (full, full - 1, full):
        samples = torch.arange(size) % smoke.B
        _assert_finite_step(model, _rows(batch, samples, smoke.B))


@pytest.mark.parametrize("package", PACKAGES)
def test_validation_changes_nothing(package):
    """Validation leaves weights, queues and counters alone, and training goes on.

    Lightning validates in inference mode: a tensor created there and kept by the
    model would break the next backward pass.
    """
    smoke = _smoke(package)
    model = smoke.build()
    fit, validate = smoke.make_batch("fit"), smoke.make_batch("validate")
    for _ in range(2):
        before = {k: v.clone() for k, v in model.state_dict().items()}
        model.eval()
        with torch.inference_mode():
            _run(model, validate, "validate")
            if package not in NO_TRAINING_BATCH_IN_EVAL:
                _run(model, fit, "validate")
        after = model.state_dict()
        assert after.keys() == before.keys()
        changed = [
            k
            for k, v in before.items()
            if not torch.equal(after[k], v) and not k.endswith(PROJECTION_COUNTERS)
        ]
        assert not changed, f"validation changed {changed}"
        _assert_finite_step(model.train(), fit)


@pytest.mark.parametrize("package", PACKAGES)
def test_mixed_precision_step_is_finite(package):
    smoke = _smoke(package)
    model, batch = smoke.build().train(), smoke.make_batch("fit")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = _run(model, batch, "fit")["loss"]
    loss.backward()
    assert torch.isfinite(loss)
    for name, param in model.named_parameters():
        assert param.grad is None or torch.isfinite(param.grad).all(), name


@pytest.mark.parametrize("package", PACKAGES)
def test_trainer_fits_and_validates(package):
    """Two epochs with the method's callbacks, optimizers and a smaller last batch."""
    smoke = _smoke(package)
    model, batch = smoke.build(), smoke.make_batch("fit")
    if getattr(model, "optim", None) is None:
        model.optim = {"optimizer": {"type": "AdamW", "lr": 1e-3}}
    before = {k: v.clone() for k, v in model.named_parameters()}
    full = 2 * smoke.B
    train = [
        _rows(batch, torch.arange(size) % smoke.B, smoke.B) for size in (full, full - 1)
    ]
    trainer = pl.Trainer(
        accelerator="cpu",
        max_epochs=2,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(
        model,
        torch.utils.data.DataLoader(train, batch_size=None),
        torch.utils.data.DataLoader([smoke.make_batch("validate")], batch_size=None),
    )
    assert trainer.global_step >= 4
    params = dict(model.named_parameters())
    assert all(torch.isfinite(p).all() for p in params.values())
    assert any(not torch.equal(before[k], p) for k, p in params.items())
