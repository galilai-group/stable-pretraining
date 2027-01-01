"""MoCo v3: forward function against an explicit symmetric InfoNCE reference."""

import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import stable_pretraining as spt
from stable_pretraining.methods.mocov3 import MoCov3, mocov3

pytestmark = pytest.mark.unit

B = 4


def _model(**kwargs) -> MoCov3:
    torch.manual_seed(0)
    backbone = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
    )
    return MoCov3(
        encoder_name=backbone,
        projector_dims=(16, 16, 8),
        predictor_hidden_dim=16,
        **kwargs,
    )


def _views(seed: int):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, 3, 8, 8, generator=g), torch.randn(B, 3, 8, 8, generator=g)


def _contrast(p, t, temperature):
    p, t = F.normalize(p.double(), dim=-1), F.normalize(t.double(), dim=-1)
    logits = p @ t.T / temperature
    return F.cross_entropy(logits, torch.arange(len(p)))


def test_loss_matches_symmetric_infonce_reference():
    model = _model(temperature=0.2).train()
    reference = copy.deepcopy(model)
    view1, view2 = _views(0)
    out = model(view1, view2)
    # Recompute on an identical copy (BatchNorm in train mode: same batches).
    s1, s2 = reference.backbone.student(view1), reference.backbone.student(view2)
    p1 = reference.predictor(reference.projector.student(s1))
    p2 = reference.predictor(reference.projector.student(s2))
    with torch.no_grad():
        t1, t2 = reference.backbone.teacher(view1), reference.backbone.teacher(view2)
        z1, z2 = reference.projector.teacher(t1), reference.projector.teacher(t2)
    expected = (_contrast(p1, z2, 0.2) + _contrast(p2, z1, 0.2)) / 2
    torch.testing.assert_close(out.loss.double(), expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(out.embedding, torch.cat([t1, t2]))
    torch.testing.assert_close(out.prediction, torch.cat([p1, p2]))
    torch.testing.assert_close(out.target, torch.cat([z1, z2]))
    assert not out.embedding.requires_grad and not out.target.requires_grad
    out.loss.backward()
    assert all(p.grad is None for p in model.backbone.teacher.parameters())
    assert all(p.grad is not None for p in model.predictor.parameters())


def test_eval_and_single_view_return_teacher_embeddings():
    model = _model().train()
    view1, view2 = _views(0)
    single = model(view1)
    assert single.loss is None
    torch.testing.assert_close(single.embedding, model.backbone.teacher(view1))
    model.eval()
    out = model(view1, view2)
    assert out.loss is None and set(out) == {"embedding"}
    expected = torch.cat([model.backbone.teacher(view1), model.backbone.teacher(view2)])
    torch.testing.assert_close(out.embedding, expected)


def test_dict_batch_labels_and_view_count():
    model = _model().train()
    view1, view2 = _views(0)
    label = torch.arange(B)
    out = model(
        {"views": [{"image": view1, "label": label}, {"image": view2, "label": label}]},
        stage="fit",
    )
    torch.testing.assert_close(out["label"], torch.cat([label, label]))
    with pytest.raises(ValueError, match="exactly 2 views"):
        model({"views": [{"image": view1}] * 3}, stage="fit")


def test_spt_module_with_forward_function_matches_class():
    model = _model().train()
    clone = copy.deepcopy(model)
    module = spt.Module(
        forward=mocov3,
        backbone=clone.backbone,
        projector=clone.projector,
        predictor=clone.predictor,
        temperature=clone.temperature,
    ).train()
    view1, view2 = _views(0)
    expected = model(view1, view2)
    got = module({"views": [{"image": view1}, {"image": view2}]}, stage="fit")
    torch.testing.assert_close(got["loss"], expected.loss)
