"""Properties of every loss that compares two views of a batch.

The losses are found from their signature, so a new one is tested without extra code.
Values are checked in the tests of each loss; here we check that samples are paired
correctly and that unusual batches do not give NaN.
"""

import inspect

import pytest
import torch
import torch.nn.functional as F

import stable_pretraining.losses as losses

pytestmark = pytest.mark.unit

DIM = 8
# Constructor arguments of the losses that need some.
ARGS = {"CorInfoMaxLoss": (DIM,), "LossyMultimodalJEPALoss": (DIM // 2,)}
# Losses whose value says nothing about how well the two views match: FlatNCE is always
# 1 (only its gradient matters) and RDMReg compares each view with random targets.
NO_PAIRING = {"FlatNCELoss", "RDMReg"}
# Losses whose two inputs are not matrices ``[N, D]`` of one view each.
OTHER_INPUTS = {
    "DINOv1Loss",
    "DINOv2Loss",
    "RCauxLoss",
    "SimDINOv2Loss",
    "TS2VecLoss",
    "iBOTPatchLoss",
}


def _takes_two_views(loss) -> bool:
    if not isinstance(loss, type) or loss.forward is torch.nn.Module.forward:
        return False
    params = list(inspect.signature(loss.forward).parameters.values())[1:]
    return sum(p.default is p.empty for p in params) == 2


NAMES = sorted(
    n
    for n in set(losses.__all__) - OTHER_INPUTS
    if _takes_two_views(getattr(losses, n))
)


def _loss(name, x, y):
    torch.manual_seed(0)  # initial weights and random projections
    out = getattr(losses, name)(*ARGS.get(name, ()))(x, y)
    return out["loss"] if isinstance(out, dict) else out


def _views(samples, dim=DIM):
    generator = torch.Generator().manual_seed(samples)
    x, noise = torch.randn(2, samples, dim, generator=generator)
    return x, x + 0.3 * noise


def test_losses_are_found():
    assert len(NAMES) >= 20
    assert {"NTXEntLoss", "BYOLLoss", "VICRegLoss", "CLIPLoss"} <= set(NAMES)


@pytest.mark.parametrize("samples", [2, 6, DIM, 11])
@pytest.mark.parametrize("name", NAMES)
def test_order_of_samples_does_not_matter(name, samples):
    x, y = _views(samples)
    order = torch.arange(samples).roll(1)
    torch.testing.assert_close(
        _loss(name, x[order], y[order]), _loss(name, x, y), rtol=1e-4, atol=1e-4
    )


@pytest.mark.parametrize("samples", [6, DIM, 11])
@pytest.mark.parametrize("name", sorted(set(NAMES) - NO_PAIRING))
def test_matching_views_have_a_lower_loss(name, samples):
    """Fails if a sample is compared with the view of another one."""
    x, y = _views(samples)
    assert _loss(name, x, y) < _loss(name, x, y.roll(1, 0)) - 1e-4


@pytest.mark.parametrize(
    "case", ["identical", "collapsed", "zeros", "zero_row", "large", "small", "two"]
)
@pytest.mark.parametrize("name", NAMES)
def test_unusual_batches_give_finite_loss_and_gradients(name, case):
    x, y = _views(6)
    x, y = {
        "identical": (x, x),
        "collapsed": (x[:1].expand(6, -1), x[:1].expand(6, -1)),
        "zeros": (x * 0, y * 0),
        "zero_row": (F.pad(x[:5], (0, 0, 0, 1)), y),
        "large": (x * 1e4, y * 1e4),
        "small": (x * 1e-6, y * 1e-6),
        "two": (x[:2], y[:2]),
    }[case]
    x, y = x.clone().requires_grad_(), y.clone().requires_grad_()
    loss = _loss(name, x, y)
    assert loss.ndim == 0 and torch.isfinite(loss)
    for grad in torch.autograd.grad(loss, (x, y), allow_unused=True):
        assert grad is None or torch.isfinite(grad).all()


def test_dino_compares_each_sample_with_its_own_teacher():
    """Views come first here, and there are as many of them as samples."""
    logits = 5 * torch.randn(3, 3, DIM, generator=torch.Generator().manual_seed(0))
    logits[1:] = logits[:1]  # the views of a sample agree
    teacher = (logits[:2] / 0.1).softmax(-1)
    expected = -(teacher[0] * (logits[0] / 0.1).log_softmax(-1)).sum(-1).mean()

    loss = losses.DINOv1Loss()
    torch.testing.assert_close(loss(logits, teacher), expected)
    assert loss(logits, teacher.roll(1, dims=1)) > expected + 0.1
