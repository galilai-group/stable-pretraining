"""Numerical and API tests for PIRL and its forward function ``forward.pirl``."""

import copy
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from torch import nn

import stable_pretraining as spt
from stable_pretraining.methods import PIRL
from stable_pretraining.methods.pirl.forward import _shuffle_patches

pytestmark = pytest.mark.unit

B = 4


def _backbone() -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(3, 6, 3, padding=1),
        nn.BatchNorm2d(6),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
    )


def _model(**kwargs) -> PIRL:
    torch.manual_seed(0)
    config = dict(projector_dim=8, queue_length=32, jigsaw_grid=2)
    config.update(kwargs)
    model = PIRL(encoder_name=_backbone(), **config)
    model.log = Mock()
    return model


def _images(seed=1, dtype=torch.float32) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, 3, 8, 8, generator=g, dtype=dtype)


def _reference_loss(model, images, past, temperature, lam, seed):
    """Independent float64 NCE terms of PIRL (jigsaw->image, image->image)."""
    torch.manual_seed(seed)
    jigsaw = _shuffle_patches(images, grid=model.jigsaw_grid)
    with torch.no_grad():
        z_img = F.normalize(model.proj_image(model.backbone(images)), dim=-1)
        z_jig = F.normalize(model.proj_jigsaw(model.backbone(jigsaw)), dim=-1)
    past = past.to(z_img.dtype)  # negatives: keys of earlier batches only

    def nce(query, positive):
        logits = torch.cat(
            [(query * positive).sum(-1, keepdim=True), query @ past.T], dim=1
        )
        return -torch.log_softmax(logits / temperature, dim=1)[:, 0].mean()

    return lam * nce(z_jig, z_img) + (1 - lam) * nce(z_img, z_img), z_img


def test_loss_matches_float64_reference_over_consecutive_steps():
    model = _model(temperature=0.2, lambda_pirl=0.3).double().train()
    # The bank starts full of random unit vectors.
    bank = model.queue.get().clone()
    torch.testing.assert_close(bank.norm(dim=-1), torch.ones(32, dtype=bank.dtype))
    first, second = _images(1, torch.float64), _images(2, torch.float64)

    torch.manual_seed(7)
    out = model({"image": first}, stage="fit")
    expected, keys = _reference_loss(model, first, bank, 0.2, 0.3, seed=7)
    torch.testing.assert_close(out["loss"], expected, rtol=1e-10, atol=1e-10)

    # The keys of the first batch replaced the oldest ones, in float32.
    bank = torch.cat([keys.float().double(), bank[B:]])
    torch.testing.assert_close(model.queue.get(), bank, rtol=0, atol=0)
    torch.manual_seed(8)
    out = model({"image": second}, stage="fit")
    expected, _ = _reference_loss(model, second, bank, 0.2, 0.3, seed=8)
    torch.testing.assert_close(out["loss"], expected, rtol=1e-10, atol=1e-10)


def test_training_returns_image_embedding_and_label_and_fills_the_bank():
    model = _model().train()
    images = _images()
    out = model({"image": images, "label": torch.arange(B)}, stage="fit")
    torch.testing.assert_close(out["embedding"], model.backbone(images))
    assert out["label"].tolist() == list(range(B))
    keys = F.normalize(model.proj_image(out["embedding"]), dim=-1)
    torch.testing.assert_close(model.queue.get()[:B], keys.detach())
    out["loss"].backward()
    for head in (model.proj_image, model.proj_jigsaw, model.backbone):
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0 for p in head.parameters()
        )


def test_multi_view_batch_uses_the_first_view_only():
    model = _model().train()
    images = _images()
    a, b = copy.deepcopy(model), copy.deepcopy(model)
    torch.manual_seed(3)
    single = a({"image": images}, stage="fit")
    torch.manual_seed(3)
    multi = b({"views": [{"image": images}, {"image": _images(9)}]}, stage="fit")
    for key in ("loss", "embedding"):
        torch.testing.assert_close(multi[key], single[key], rtol=0, atol=0)
    # The tensor call trains on (view1, view2), ignoring view2 the same way;
    # a single tensor only embeds (as before the method-folder reorganisation).
    c, d = copy.deepcopy(model), copy.deepcopy(model)
    bank = model.queue.get().clone()
    torch.manual_seed(3)
    two = c(images, _images(9))
    torch.testing.assert_close(two.loss, single["loss"], rtol=0, atol=0)
    one = d(images)
    assert one.loss is None
    torch.testing.assert_close(d.queue.get(), bank, rtol=0, atol=0)


def test_evaluation_returns_embedding_only_and_keeps_the_bank():
    model = _model().eval()
    images = _images()
    bank = model.queue.get().clone()
    with torch.no_grad():
        out = model({"image": images, "label": torch.arange(B)}, stage="validate")
        tensor = model(images, _images(2))
    assert set(out) == {"embedding", "label"}
    torch.testing.assert_close(out["embedding"], model.backbone(images))
    assert tensor.loss is None
    torch.testing.assert_close(model.queue.get(), bank, rtol=0, atol=0)


def test_jigsaw_permutes_whole_patches():
    images = torch.arange(2 * 1 * 4 * 4, dtype=torch.float32).reshape(2, 1, 4, 4)
    torch.manual_seed(0)
    jigsaw = _shuffle_patches(images, grid=2)
    for image, shuffled in zip(images, jigsaw):
        patches = {
            tuple(p.flatten().tolist())
            for p in image[0].unfold(0, 2, 2).unfold(1, 2, 2).reshape(4, 2, 2)
        }
        shuffled_patches = {
            tuple(p.flatten().tolist())
            for p in shuffled[0].unfold(0, 2, 2).unfold(1, 2, 2).reshape(4, 2, 2)
        }
        assert patches == shuffled_patches


def test_composable_module_matches_the_class():
    model = _model().train()
    reference = copy.deepcopy(model)
    module = spt.Module(
        forward=spt.forward.pirl,
        backbone=copy.deepcopy(model.backbone),
        proj_image=copy.deepcopy(model.proj_image),
        proj_jigsaw=copy.deepcopy(model.proj_jigsaw),
        queue=copy.deepcopy(model.queue),
        temperature=model.temperature,
        lambda_pirl=model.lambda_pirl,
        jigsaw_grid=model.jigsaw_grid,
    )
    module.log = Mock()
    assert spt.forward.pirl is PIRL.forward_fn
    for seed in (0, 1):  # second step reads the bank filled by the first
        batch = {"image": _images(seed + 1)}
        torch.manual_seed(seed)
        expected = reference(dict(batch), stage="fit")
        torch.manual_seed(seed)
        got = module(dict(batch), stage="fit")
        for key in ("loss", "embedding"):
            torch.testing.assert_close(got[key], expected[key], rtol=0, atol=0)
