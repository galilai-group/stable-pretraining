"""Losses must refuse batches they cannot compare instead of returning a number."""

import copy
import importlib
import inspect

import pytest
import torch

import stable_pretraining.losses as losses
from stable_pretraining.methods import _registry

pytestmark = pytest.mark.unit

DIM = 8
ARGS = {"CorInfoMaxLoss": (DIM,), "LossyMultimodalJEPALoss": (DIM // 2,)}
# RDMReg compares each view with its own random targets, not the views with each other.
# The two inputs of the others are not two views of shape ``[N, D]``.
NOT_PAIRED = {
    "DINOv1Loss",
    "DINOv2Loss",
    "RCauxLoss",
    "RDMReg",
    "SimDINOv2Loss",
    "TS2VecLoss",
    "iBOTPatchLoss",
}


def _required_inputs(loss) -> int:
    if not isinstance(loss, type) or loss.forward is torch.nn.Module.forward:
        return 0
    params = list(inspect.signature(loss.forward).parameters.values())[1:]
    return sum(p.default is p.empty for p in params)


def _cases():
    """Call every loss that compares two views as ``call(x, y)``."""
    cases = {}
    for name in sorted(set(losses.__all__) - NOT_PAIRED):
        if _required_inputs(getattr(losses, name)) == 2:
            cases[name] = getattr(losses, name)(*ARGS.get(name, ()))
    bank = torch.randn(16, DIM)
    prototypes = torch.nn.Linear(DIM, 12, bias=False)
    cases["BayesNCLLoss"] = lambda x, y: losses.BayesNCLLoss()(
        x, y, x.sigmoid(), y.sigmoid()
    )
    cases["MSFLoss"] = lambda x, y: losses.MSFLoss(topk=2)(x, y, bank)
    cases["ReSSLLoss"] = lambda x, y: losses.ReSSLLoss()(x, y, bank)
    cases["SCELoss"] = lambda x, y: losses.SCELoss()(x, y, bank)
    cases["SwAVLoss"] = lambda x, y: losses.SwAVLoss()(x, y, prototypes)
    return cases


CASES = _cases()


def test_losses_are_found():
    assert len(CASES) >= 25


@pytest.mark.parametrize("other", [1, 3, 5, 7, 12])
@pytest.mark.parametrize("name", CASES)
def test_views_of_different_batch_sizes_are_refused(name, other):
    """One row would broadcast to all others, and more rows would be mispaired."""
    x, y = torch.randn(6, DIM), torch.randn(other, DIM)
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        CASES[name](x, y)
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        CASES[name](y, x)


@pytest.mark.parametrize("name", CASES)
def test_views_of_different_widths_are_refused(name):
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        CASES[name](torch.randn(6, DIM), torch.randn(6, 1))


@pytest.mark.parametrize("name", CASES)
def test_one_sample_gives_a_number_or_an_error(name):
    x = torch.randn(1, DIM, requires_grad=True)
    try:
        out = CASES[name](x, torch.randn(1, DIM))
    except ValueError as error:
        assert str(error)
        return
    loss = out["loss"] if isinstance(out, dict) else out
    assert torch.isfinite(loss)


@pytest.mark.parametrize("package", _registry.package_names())
def test_training_on_one_sample_never_gives_nan(package):
    smoke = importlib.import_module(f"stable_pretraining.tests.methods.{package}.smoke")

    def first(value):
        if isinstance(value, torch.Tensor):
            return value[:1] if value.ndim and len(value) == smoke.B else value
        if isinstance(value, dict):
            return {k: first(v) for k, v in value.items()}
        return type(value)(first(v) for v in value)

    model = smoke.build().train()
    torch.manual_seed(0)
    try:
        loss = model(copy.copy(first(smoke.make_batch("fit"))), stage="fit")["loss"]
    except ValueError as error:
        assert str(error)
        return
    assert torch.isfinite(loss)
