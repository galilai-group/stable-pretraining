"""Unit tests for Alignment and Uniformity."""

import itertools
import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from stable_pretraining.forward import align_uniform
from stable_pretraining.losses import AlignUniformLoss
from stable_pretraining.methods import AlignUniform

pytestmark = pytest.mark.unit


def test_align_uniform_loss_matches_definition_and_backpropagates():
    torch.manual_seed(0)
    z_i = torch.randn(4, 8, requires_grad=True)
    z_j = torch.randn(4, 8, requires_grad=True)
    alpha, t = 2.0, 2.0

    loss_fn = AlignUniformLoss(alpha=alpha, t=t)
    loss, alignment, uniformity = loss_fn.loss_and_terms(z_i, z_j)

    normalized_i = F.normalize(z_i, dim=-1)
    normalized_j = F.normalize(z_j, dim=-1)
    expected_alignment = (normalized_i - normalized_j).norm(dim=-1).pow(alpha).mean()
    expected_uniformity = torch.stack(
        [
            torch.log(torch.exp(-t * torch.pdist(view).square()).mean())
            for view in (normalized_i, normalized_j)
        ]
    ).mean()

    assert torch.allclose(alignment, expected_alignment)
    assert torch.allclose(uniformity, expected_uniformity)
    assert torch.allclose(loss, expected_alignment + expected_uniformity)
    assert torch.allclose(loss_fn(z_i, z_j), loss)
    loss.backward()
    assert z_i.grad is not None and torch.isfinite(z_i.grad).all()
    assert z_j.grad is not None and torch.isfinite(z_j.grad).all()


@pytest.mark.parametrize(
    ("scale", "relationship", "t"),
    [
        (0.0, "same", 2.0),
        (1e-14, "opposite", 2.0),
        (1e15, "opposite", 2.0),
        (1.0, "same", 2.0),
        (1.0, "opposite", 1000.0),
    ],
)
def test_align_uniform_loss_extreme_inputs_are_finite(scale, relationship, t):
    base = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]]
    )
    z_i = (base * scale).requires_grad_()
    z_j = (base * scale * (1 if relationship == "same" else -1)).requires_grad_()

    loss, alignment, uniformity = AlignUniformLoss(t=t).loss_and_terms(z_i, z_j)
    for value in (loss, alignment, uniformity):
        assert torch.isfinite(value)
    loss.backward()
    for z in (z_i, z_j):
        assert z.grad is not None
        assert torch.isfinite(z.grad).all()


def test_align_uniform_loss_gathers_views_for_uniformity(monkeypatch):
    z_i = torch.randn(4, 8, requires_grad=True)
    z_j = torch.randn(4, 8, requires_grad=True)

    gathered = []

    def fake_all_gather(tensor):
        gathered.append(tensor)
        return [tensor, tensor.detach().clone()]

    monkeypatch.setattr(
        "stable_pretraining.methods.align_uniform.loss.all_gather", fake_all_gather
    )

    loss, alignment, uniformity = AlignUniformLoss().loss_and_terms(z_i, z_j)

    assert len(gathered) == 2
    assert gathered[0].shape == z_i.shape
    assert gathered[1].shape == z_j.shape
    assert torch.isfinite(loss)
    assert torch.isfinite(alignment)
    assert torch.isfinite(uniformity)
    loss.backward()


def test_align_uniform_loss_normalizes_inputs_and_applies_weights():
    torch.manual_seed(1)
    z_i = torch.randn(4, 8)
    z_j = torch.randn(4, 8)
    loss_fn = AlignUniformLoss(
        alignment_weight=0.25,
        uniformity_weight=3.0,
    )

    loss, alignment, uniformity = loss_fn.loss_and_terms(z_i, z_j)
    scaled_loss, scaled_alignment, scaled_uniformity = loss_fn.loss_and_terms(
        z_i * 10, z_j * 10
    )

    assert torch.allclose(loss, 0.25 * alignment + 3.0 * uniformity)
    assert torch.allclose(loss, scaled_loss)
    assert torch.allclose(alignment, scaled_alignment)
    assert torch.allclose(uniformity, scaled_uniformity)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"alpha": 0},
        {"t": 0},
        {"alignment_weight": -1},
        {"uniformity_weight": -1},
    ],
)
def test_align_uniform_loss_rejects_invalid_hyperparameters(kwargs):
    with pytest.raises(ValueError):
        AlignUniformLoss(**kwargs)


@pytest.mark.parametrize(
    ("z_i", "z_j"),
    [
        (torch.randn(2, 3, 4), torch.randn(2, 3, 4)),
        (torch.randn(2, 3), torch.randn(3, 3)),
        (torch.empty(0, 3), torch.empty(0, 3)),
        (torch.randn(1, 3), torch.randn(1, 3)),
    ],
)
def test_align_uniform_loss_rejects_invalid_inputs(z_i, z_j):
    with pytest.raises(ValueError):
        AlignUniformLoss()(z_i, z_j)


def test_align_uniform_forward_logs_components_and_supports_single_view():
    module = SimpleNamespace(
        backbone=nn.Identity(),
        projector=nn.Identity(),
        align_uniform_loss=AlignUniformLoss(),
        training=True,
        log=Mock(),
    )
    views = [
        {"image": torch.randn(3, 8), "label": torch.tensor([0, 1, 2])},
        {"image": torch.randn(3, 8), "label": torch.tensor([0, 1, 2])},
    ]

    output = align_uniform(module, {"views": views}, "train")

    assert output["embedding"].shape == (6, 8)
    assert output["label"].shape == (6,)
    assert output["loss"].ndim == 0
    assert output["alignment"].ndim == 0
    assert output["uniformity"].ndim == 0
    assert module.log.call_count == 3

    module.training = False
    single_view = {"image": torch.randn(3, 8), "label": torch.tensor([0, 1, 2])}
    eval_output = align_uniform(module, single_view, "val")
    assert eval_output["embedding"].shape == (3, 8)
    assert torch.equal(eval_output["label"], single_view["label"])
    assert "loss" not in eval_output


def test_align_uniform_forward_rejects_wrong_number_of_views():
    module = SimpleNamespace()
    with pytest.raises(ValueError, match="exactly 2 views"):
        align_uniform(module, {"views": [{"image": torch.randn(2, 3)}]}, "train")


def test_align_uniform_method_forward_and_eval():
    backbone = nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=3, padding=1),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
    )
    model = AlignUniform(encoder_name=backbone, projector_dims=(16,))
    view1 = torch.randn(2, 3, 32, 32)
    view2 = torch.randn(2, 3, 32, 32)

    output = model(
        {"views": [{"image": view1}, {"image": view2}]},
        stage="train",
    )
    assert output["loss"].ndim == 0 and torch.isfinite(output["loss"])
    assert output["alignment"].ndim == 0
    assert output["uniformity"].ndim == 0
    output["loss"].backward()
    assert any(
        parameter.grad is not None and parameter.grad.abs().sum() > 0
        for parameter in model.parameters()
    )

    model.eval()
    with torch.no_grad():
        eval_output = model({"image": view1}, stage="val")
    assert eval_output["embedding"].shape == (2, 8)
    assert "loss" not in eval_output


def _tiny_backbone():
    return nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=3, padding=1),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
    )


def _reference_loss(z1, z2, alpha, t, alignment_weight, uniformity_weight):
    """Independent transcription of Wang & Isola (2020), Eq. 4-5, explicit pairs."""
    x = z1 / z1.norm(dim=1, keepdim=True)
    y = z2 / z2.norm(dim=1, keepdim=True)
    alignment = ((x - y) ** 2).sum(dim=1).sqrt().pow(alpha).mean()

    def uniformity(v):
        terms = [
            torch.exp(-t * ((v[i] - v[j]) ** 2).sum())
            for i, j in itertools.combinations(range(v.shape[0]), 2)
        ]
        return torch.log(torch.stack(terms).mean())

    return (
        alignment_weight * alignment
        + uniformity_weight * (uniformity(x) + uniformity(y)) / 2
    )


def test_align_uniform_class_matches_float64_reference():
    torch.manual_seed(0)
    model = AlignUniform(
        encoder_name=_tiny_backbone(),
        projector_dims=(16, 12),
        alignment_weight=0.5,
        uniformity_weight=2.0,
        alpha=3.0,
        t=1.5,
    ).double()
    model.train()
    view1 = torch.randn(6, 3, 8, 8, dtype=torch.float64)
    view2 = torch.randn(6, 3, 8, 8, dtype=torch.float64)

    output = model(view1, view2)
    params = [p for p in model.parameters() if p.requires_grad]
    grads = torch.autograd.grad(output.loss, params, retain_graph=True)

    # The forward function projects each view separately (train-mode BatchNorm
    # uses batch statistics), so recomputing the projections gives the same ones.
    z1, z2 = (model.projector(model.backbone(v)) for v in (view1, view2))
    expected = _reference_loss(z1, z2, 3.0, 1.5, 0.5, 2.0)
    expected_grads = torch.autograd.grad(expected, params)

    torch.testing.assert_close(output.loss, expected, rtol=0, atol=1e-12)
    for grad, expected_grad in zip(grads, expected_grads):
        torch.testing.assert_close(grad, expected_grad, rtol=1e-9, atol=1e-12)
    torch.testing.assert_close(
        0.5 * output.alignment + 2.0 * output.uniformity, output.loss
    )
    assert output.embedding.shape == (12, 8)
    assert z1.shape == z2.shape == (6, 12)
    assert "projection" not in output
    assert math.isfinite(output.loss.item())


def test_align_uniform_class_eval_single_view_and_dict_stage():
    model = AlignUniform(encoder_name=_tiny_backbone(), projector_dims=(16,))
    model.eval()
    view = torch.randn(3, 3, 8, 8)
    with torch.no_grad():
        output = model(view)
    assert output.embedding.shape == (3, 8)
    assert "projection" not in output
    assert output.loss is None

    with pytest.raises(ValueError, match="needs a stage"):
        model({"image": view})


def test_align_uniform_class_tensor_and_dict_paths_agree():
    torch.manual_seed(0)
    model = AlignUniform(encoder_name=_tiny_backbone(), projector_dims=(16, 8))
    model.train()
    model.log = Mock()
    view1 = torch.randn(4, 3, 8, 8)
    view2 = torch.randn(4, 3, 8, 8)

    tensor_out = model(view1, view2)
    dict_out = model(
        {"views": [{"image": view1}, {"image": view2}]},
        stage="fit",
    )
    torch.testing.assert_close(tensor_out.loss, dict_out["loss"])
    torch.testing.assert_close(tensor_out.embedding, dict_out["embedding"])

    positional_out = model(
        {"views": [{"image": view1}, {"image": view2}]},
        "fit",
    )
    torch.testing.assert_close(tensor_out.loss, positional_out["loss"])
