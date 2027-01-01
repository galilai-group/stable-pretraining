"""Automatic speedups must not change what any method computes.

Every method trains two steps from its smoke test, with and without speedups. A new
method is covered as soon as its folder exists.
"""

import copy
import importlib

import pytest
import timm
import torch
from loguru import logger

import stable_pretraining as spt
from stable_pretraining.backbone.utils import compile_blocks
from stable_pretraining.methods import _common, _registry

pytestmark = pytest.mark.unit
PACKAGES = _registry.package_names()


def train(package, monkeypatch, enabled):
    """Losses, gradients and warnings of two training steps."""
    monkeypatch.setattr(spt.get_config(), "_auto_speedup", enabled)
    smoke = importlib.import_module(f"stable_pretraining.tests.methods.{package}.smoke")
    torch.manual_seed(0)
    model = smoke.build().train()
    names = list(model.state_dict())
    if enabled:
        compile_blocks(model, backend="eager")
        assert list(model.state_dict()) == names, (
            "compiling renamed the checkpoint keys"
        )
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=0.05)
    warnings, results = [], []
    sink = logger.add(warnings.append, level="WARNING", format="{message}")
    try:
        for step in range(2):
            torch.manual_seed(step)
            out = model(copy.copy(smoke.make_batch("fit")), stage="fit")
            optimizer.zero_grad()
            out["loss"].backward()
            grads = [p.grad.norm() for p in params if p.grad is not None]
            optimizer.step()
            results.append((out["loss"].detach(), torch.stack(grads)))
    finally:
        logger.remove(sink)
    return results, [w for w in warnings if "torch.compile failed" in w]


@pytest.mark.parametrize("package", PACKAGES)
def test_speedups_do_not_change_training(package, monkeypatch):
    plain, _ = train(package, monkeypatch, enabled=False)
    fast, failures = train(package, monkeypatch, enabled=True)
    assert not failures
    for (loss, grads), (fast_loss, fast_grads) in zip(plain, fast):
        torch.testing.assert_close(fast_loss, loss, rtol=1e-3, atol=1e-5)
        torch.testing.assert_close(fast_grads, grads, rtol=1e-2, atol=1e-4)


def build_two_view_vit(name):
    """The method ``name`` with a small ViT, whose views can share a batch."""
    torch.manual_seed(0)
    vit = timm.create_model("vit_tiny_patch16_224", depth=2, num_classes=0)
    return getattr(spt.methods, name)(encoder_name=vit)


@pytest.mark.parametrize("name", ["SimCLR", "BarlowTwins", "VICReg", "BYOL"])
def test_views_in_one_batch_give_the_same_loss(name, monkeypatch):
    losses, calls = [], []
    split = _common.groupby
    monkeypatch.setattr(
        _common, "groupby", lambda *a, **k: (calls.append(1), split(*a, **k))[1]
    )
    for enabled in (False, True):
        monkeypatch.setattr(spt.get_config(), "_auto_speedup", enabled)
        model = build_two_view_vit(name).train()
        torch.manual_seed(1)
        views = [{"image": torch.randn(4, 3, 224, 224)} for _ in range(2)]
        loss = model({"views": views}, stage="fit")["loss"]
        loss.backward()
        grad = torch.stack(
            [p.grad.norm() for p in model.parameters() if p.grad is not None]
        )
        losses.append((loss.detach(), grad))
        assert bool(calls) is enabled, "the views were not batched as expected"
    torch.testing.assert_close(losses[1][0], losses[0][0], rtol=1e-3, atol=1e-5)
    torch.testing.assert_close(losses[1][1], losses[0][1], rtol=1e-2, atol=1e-3)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="needs CUDA"
            ),
        ),
    ],
)
@pytest.mark.parametrize("package", PACKAGES)
def test_bf16_works_and_stays_finite(package, device):
    """bf16 is the default precision on CUDA, so every method must train in it."""

    def move(x):
        if isinstance(x, dict):
            return {k: move(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return type(x)(move(v) for v in x)
        return x.to(device) if torch.is_tensor(x) else x

    smoke = importlib.import_module(f"stable_pretraining.tests.methods.{package}.smoke")
    torch.manual_seed(0)
    model = smoke.build().train().to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=0.05)
    for step in range(3):
        torch.manual_seed(step)
        batch = move(copy.copy(smoke.make_batch("fit")))
        with torch.autocast(device, torch.bfloat16):
            loss = model(batch, stage="fit")["loss"]
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        assert torch.isfinite(loss), f"loss {loss} at step {step}"
    assert all(torch.isfinite(p).all() for p in params)


@pytest.mark.parametrize("package", ["dinov2", "dinov3", "ibot"])
def test_patch_heads_only_get_masked_patches(package):
    smoke = importlib.import_module(f"stable_pretraining.tests.methods.{package}.smoke")
    model = smoke.build().train()
    rows = []
    for head in (model.patch_head.student, model.patch_head.teacher):
        head.register_forward_hook(lambda module, args, out: rows.append(len(args[0])))
    model(smoke.make_batch("fit"), stage="fit")
    # 2 global views of 4 images with 16 patches, of which 30% (5) are masked.
    assert rows == [2 * 4 * 5] * 2
