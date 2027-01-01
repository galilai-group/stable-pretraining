"""Numerical and API tests for TiCO and its forward function ``forward.tico``."""

import copy
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from torch import nn

import stable_pretraining as spt
from stable_pretraining.methods import TiCO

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


def _model(**kwargs) -> TiCO:
    torch.manual_seed(0)
    model = TiCO(encoder_name=_backbone(), projector_dims=(16, 8), **kwargs)
    model.log = Mock()
    return model


def _views(dtype=torch.float32):
    g = torch.Generator().manual_seed(1)
    return (
        torch.randn(B, 3, 8, 8, generator=g, dtype=dtype),
        torch.randn(B, 3, 8, 8, generator=g, dtype=dtype),
    )


def _batch(label=True) -> dict:
    v1, v2 = _views()
    views = [{"image": v1}, {"image": v2}]
    if label:
        for view in views:
            view["label"] = torch.arange(B)
    return {"views": views}


def test_loss_and_covariance_update_match_float64_reference():
    model = _model(beta=0.8, rho=3.0).double().train()
    c0 = torch.randn(
        8, 8, generator=torch.Generator().manual_seed(2), dtype=torch.float64
    )
    model.C.copy_(c0 @ c0.T / 8)
    before = model.C.clone()
    v1, v2 = _views(torch.float64)

    out = model(v1, v2)

    # Reference recomputed from the same networks (train-mode BatchNorm uses
    # batch statistics, so the second pass gives the same features).
    with torch.no_grad():
        h1, h2 = model.backbone(v1), model.backbone(v2)
        z1 = F.normalize(model.projector(h1), dim=-1)
        z2 = F.normalize(model.projector(h2), dim=-1)
    # The covariance statistics are accumulated in float32, as in forward.tico.
    z = torch.cat([z1, z2]).float()
    expected_c = 0.8 * before + 0.2 * ((z.T @ z) / (2 * B)).double()
    torch.testing.assert_close(model.C, expected_c, rtol=1e-12, atol=1e-12)
    invariance = 2 - 2 * (z1 * z2).sum(-1).mean()
    covariance = torch.einsum("bi,ij,bj->b", z1, expected_c, z1).mean()
    torch.testing.assert_close(
        out.loss, invariance + 3.0 * covariance, rtol=1e-10, atol=1e-10
    )
    torch.testing.assert_close(out.embedding, torch.cat([h1, h2]))


def test_constant_projections_are_penalized():
    model = _model(beta=0.9, rho=3.0).train()
    nn.init.zeros_(model.projector[-1].weight)
    nn.init.ones_(model.projector[-1].bias)
    loss = model(_batch(), stage="fit")["loss"]
    # All projections equal one unit vector v: the invariance term is 0, the
    # first update gives C = 0.1 v v^T, and so v^T C v = 0.1.
    torch.testing.assert_close(loss, torch.tensor(3.0 * 0.1))


def test_loss_backpropagates_but_not_into_the_covariance():
    model = _model().train()
    model.C.copy_(torch.eye(8) * 0.1)
    out = model(_batch(), stage="fit")
    out["loss"].backward()
    assert not model.C.requires_grad
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.backbone.parameters()
    )
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.projector.parameters()
    )


def test_labels_follow_the_view_order():
    out = _model().train()(_batch(), stage="fit")
    assert out["label"].tolist() == list(range(B)) * 2
    assert "label" not in _model().train()(_batch(label=False), stage="fit")


def test_evaluation_returns_embedding_only_and_keeps_the_covariance():
    model = _model().eval()
    before = model.C.clone()
    v1, v2 = _views()
    with torch.no_grad():
        single = model({"image": v1, "label": torch.arange(B)}, stage="validate")
        pair = model(_batch(), stage="validate")
        tensor = model(v1)
    torch.testing.assert_close(single["embedding"], model.backbone(v1))
    assert set(single) == {"embedding", "label"}
    assert pair["embedding"].shape == (2 * B, 6) and "loss" not in pair
    assert tensor.loss is None
    torch.testing.assert_close(tensor.embedding, single["embedding"])
    assert torch.equal(model.C, before)


def test_requires_exactly_two_views():
    batch = _batch()
    batch["views"].append(batch["views"][0])
    with pytest.raises(ValueError, match="exactly 2 views"):
        _model().train()(batch, stage="fit")


def test_composable_module_matches_the_class():
    model = _model().train()
    model.C.copy_(torch.eye(8) * 0.1)
    reference = copy.deepcopy(model)
    module = spt.Module(
        forward=spt.forward.tico,
        backbone=copy.deepcopy(model.backbone),
        projector=copy.deepcopy(model.projector),
        C=model.C.clone(),
        beta=model.beta,
        rho=model.rho,
    )
    module.log = Mock()
    expected = reference(_batch(), stage="fit")
    got = module(_batch(), stage="fit")
    assert spt.forward.tico is TiCO.forward_fn
    for key in ("loss", "embedding", "label"):
        torch.testing.assert_close(got[key], expected[key], rtol=0, atol=0)
    torch.testing.assert_close(module.C, reference.C, rtol=0, atol=0)
