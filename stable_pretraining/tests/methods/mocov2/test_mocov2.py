"""MoCo v2: forward function against an explicit InfoNCE reference, queue state."""

import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import stable_pretraining as spt
from stable_pretraining.methods.mocov2 import MoCov2, mocov2

pytestmark = pytest.mark.unit

B = 4


def _model(**kwargs) -> MoCov2:
    torch.manual_seed(0)
    backbone = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
    )
    kwargs.setdefault("queue_length", 6)
    return MoCov2(encoder_name=backbone, projector_dims=(16, 8), **kwargs)


def _views(seed: int):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, 3, 8, 8, generator=g), torch.randn(B, 3, 8, 8, generator=g)


def _reference_loss(model, view1, view2, queue, temperature):
    """MoCo InfoNCE in float64 against the given negatives ``queue``."""
    with torch.no_grad():
        q = model.projector.student(model.backbone.student(view1)).double()
        k = model.projector.teacher(model.backbone.teacher(view2)).double()
    q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
    logits = torch.cat([(q * k).sum(1, keepdim=True), q @ queue.double().T], dim=1)
    logits = logits / temperature
    return (logits.logsumexp(dim=1) - logits[:, 0]).mean()


def test_loss_and_queue_over_consecutive_steps():
    model = _model(temperature=0.2).train()
    history = [model.queue.get().clone()]  # every key ever enqueued, oldest first
    # The queue starts full of random unit vectors.
    torch.testing.assert_close(history[0].norm(dim=-1), torch.ones(6))
    for step in range(3):  # the queue (length 6) wraps on the second step
        view1, view2 = _views(step)
        past = model.queue.get().clone()  # negatives come from earlier batches only
        out = model(view1, view2)
        history.append(out["keys"].detach())
        # The current keys are enqueued after the loss.
        queue = model.queue.get()
        assert len(queue) == 6
        newest = torch.cat(history)[-len(queue) :]
        assert torch.cdist(newest, queue).min(dim=1).values.max() < 1e-6
        assert torch.cdist(queue, newest).min(dim=1).values.max() < 1e-6
        expected = _reference_loss(model, view1, view2, past, 0.2)
        torch.testing.assert_close(out.loss.double(), expected, rtol=1e-5, atol=1e-6)
        assert out.embedding.shape == (B, 8) and not out.embedding.requires_grad
        torch.testing.assert_close(out.queries.norm(dim=-1), torch.ones(B))
        out.loss.backward()
        assert all(p.grad is None for p in model.backbone.teacher.parameters())


def test_own_key_is_not_a_negative():
    model = _model().train()
    model(*_views(0))
    past = model.queue.get().clone()
    view, _ = _views(1)
    # Same image and same weights: each query equals its own key.
    model.backbone.teacher.load_state_dict(model.backbone.student.state_dict())
    model.projector.teacher.load_state_dict(model.projector.student.state_dict())
    out = model(view, view)
    negatives = (out.queries @ past.T / model.temperature).exp().sum(dim=1)
    positive = torch.tensor(1 / model.temperature).exp()
    expected = torch.log1p(negatives / positive).mean()
    torch.testing.assert_close(out.loss, expected, rtol=1e-4, atol=1e-6)


def test_eval_and_single_view_embed_without_touching_queue():
    model = _model().train()
    model(*_views(0))
    queue = model.queue.get().clone()
    view1, view2 = _views(1)
    single = model(view1)  # train mode, one view: embedding only
    assert single.loss is None
    torch.testing.assert_close(single.embedding, model.backbone.teacher(view1))
    model.eval()
    out = model(view1, view2)
    assert out.loss is None and out.embedding.shape == (B, 8)
    torch.testing.assert_close(out.embedding, model.backbone.teacher(view1))
    torch.testing.assert_close(model.queue.get(), queue, rtol=0, atol=0)


def test_dict_batch_labels_and_view_count():
    model = _model().train()
    view1, view2 = _views(0)
    label = torch.arange(B)
    out = model(
        {"views": [{"image": view1, "label": label}, {"image": view2, "label": label}]},
        stage="fit",
    )
    torch.testing.assert_close(out["label"], label)
    out = model({"image": view1, "label": label}, stage="validate")
    assert set(out) == {"embedding", "label"}
    with pytest.raises(ValueError, match="exactly 2 views"):
        model({"views": [{"image": view1}] * 3}, stage="fit")


def test_validate_stage_in_train_mode_does_not_train():
    model = _model().train()
    queue = model.queue.get().clone()
    out = model({"views": [{"image": v} for v in _views(0)]}, stage="validate")
    assert "loss" not in out
    torch.testing.assert_close(model.queue.get(), queue, rtol=0, atol=0)


def test_spt_module_with_forward_function_matches_class():
    model = _model().train()
    clone = copy.deepcopy(model)
    module = spt.Module(
        forward=mocov2,
        backbone=clone.backbone,
        projector=clone.projector,
        queue=clone.queue,
        temperature=clone.temperature,
    ).train()
    for step in range(2):
        view1, view2 = _views(step)
        expected = model(view1, view2)
        got = module({"views": [{"image": view1}, {"image": view2}]}, stage="fit")
        torch.testing.assert_close(got["loss"], expected.loss)
    torch.testing.assert_close(module.queue.get(), model.queue.get())
