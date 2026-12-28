"""Unit tests for optional KoLeo regularization in DINOv2."""

import copy

import pytest
import torch

from stable_pretraining.methods.dinov2 import DINOv2
from stable_pretraining.methods.dinov2.forward import dinov2
from stable_pretraining.methods.dinov3.forward import _koleo_loss as dinov3_koleo_loss
from stable_pretraining.tests.methods.dinov2.smoke import _vit, make_batch

pytestmark = pytest.mark.unit


def _build_dinov2(koleo_weight: float | None = None) -> DINOv2:
    torch.manual_seed(0)
    kwargs = dict(
        encoder_name=_vit(),
        projector_hidden_dim=16,
        projector_bottleneck_dim=8,
        n_cls_prototypes=16,
        n_patch_prototypes=8,
        image_size=32,
    )
    if koleo_weight is not None:
        kwargs["koleo_weight"] = koleo_weight
    return DINOv2(**kwargs)


def test_default_koleo_weight_is_zero_and_omits_loss_koleo():
    model = _build_dinov2().train()
    assert model.koleo_weight == 0.0
    torch.manual_seed(0)
    out = model(make_batch("fit"), stage="fit")
    assert "loss_koleo" not in out
    expected = out["loss_cls"] + model.patch_loss_weight * out["loss_patch"]
    torch.testing.assert_close(out["loss"], expected)


def test_koleo_weight_adds_weighted_term_and_matches_dinov3_formula(monkeypatch):
    import stable_pretraining.methods.dinov2.forward as dinov2_fwd

    base_model = _build_dinov2(koleo_weight=0.0).train()
    koleo_model = _build_dinov2(koleo_weight=0.1).train()
    koleo_model.load_state_dict(base_model.state_dict())

    batch = make_batch("fit")
    torch.manual_seed(7)
    base_out = base_model(copy.copy(batch), stage="fit")

    captured = {"koleo_zs": [], "koleo_losses": []}

    def _capture_cls_input(module, args):
        captured.setdefault("s_cls_g", args[0].detach().clone())

    def _capture_koleo_input(z):
        captured["koleo_zs"].append(z.detach().clone())
        val = dinov3_koleo_loss(z)
        captured["koleo_losses"].append(val.detach().clone())
        return val

    handle = koleo_model.cls_head.student.register_forward_pre_hook(_capture_cls_input)
    monkeypatch.setattr(dinov2_fwd, "_koleo_loss", _capture_koleo_input)
    try:
        torch.manual_seed(7)
        koleo_out = koleo_model(copy.copy(batch), stage="fit")
    finally:
        handle.remove()

    assert "loss_koleo" in koleo_out
    assert not koleo_out["loss_koleo"].requires_grad
    assert koleo_out["loss_koleo"].ndim == 0
    assert torch.isfinite(koleo_out["loss_koleo"])

    # KoLeo runs on each global view's student CLS embeddings and sums them.
    n_global = sum(k.startswith("global") for k in batch["views"])
    batch_size = batch["views"]["global_0"]["image"].shape[0]
    assert len(captured["koleo_zs"]) == n_global
    for idx, z in enumerate(captured["koleo_zs"]):
        torch.testing.assert_close(
            z, captured["s_cls_g"][idx * batch_size : (idx + 1) * batch_size]
        )
    torch.testing.assert_close(koleo_out["loss_koleo"], sum(captured["koleo_losses"]))

    torch.testing.assert_close(koleo_out["loss_cls"], base_out["loss_cls"])
    torch.testing.assert_close(koleo_out["loss_patch"], base_out["loss_patch"])
    torch.testing.assert_close(
        koleo_out["loss"],
        base_out["loss"] + 0.1 * koleo_out["loss_koleo"],
    )


def test_koleo_loss_prefers_spread_features_and_handles_singleton_batch():
    from stable_pretraining.methods.dinov2.forward import _koleo_loss

    collapsed = torch.ones(4, 8, requires_grad=True)
    spread = torch.eye(4, 8, requires_grad=True)

    loss_collapsed = _koleo_loss(collapsed)
    loss_spread = _koleo_loss(spread)
    assert loss_collapsed > loss_spread

    loss_collapsed.backward()
    assert collapsed.grad is not None and torch.isfinite(collapsed.grad).all()
    loss_spread.backward()
    assert spread.grad is not None and torch.isfinite(spread.grad).all()

    singleton = torch.randn(1, 8)
    assert _koleo_loss(singleton).item() == 0.0

    # Parity with DINOv3's _koleo_loss for B >= 2.
    torch.manual_seed(0)
    sample = torch.randn(6, 24)
    torch.testing.assert_close(_koleo_loss(sample), dinov3_koleo_loss(sample))


def test_koleo_loss_fp16_collapsed_is_finite():
    from stable_pretraining.methods.dinov2.forward import _koleo_loss

    collapsed = torch.ones(4, 8, dtype=torch.float16, requires_grad=True)
    loss = _koleo_loss(collapsed)
    assert torch.isfinite(loss)
    loss.backward()
    assert collapsed.grad is not None and torch.isfinite(collapsed.grad).all()


def test_koleo_weight_singleton_batch_through_forward():
    model = _build_dinov2(koleo_weight=0.5).train()
    singleton_batch = {
        "views": {
            "global_0": {
                "image": torch.randn(
                    1, 3, 32, 32, generator=torch.Generator().manual_seed(1)
                ),
                "label": torch.tensor([0]),
            },
            "global_1": {
                "image": torch.randn(
                    1, 3, 32, 32, generator=torch.Generator().manual_seed(2)
                ),
                "label": torch.tensor([0]),
            },
        }
    }
    torch.manual_seed(0)
    out = model(singleton_batch, stage="fit")
    assert out["loss_koleo"].item() == 0.0
    expected = out["loss_cls"] + model.patch_loss_weight * out["loss_patch"]
    torch.testing.assert_close(out["loss"], expected)


def test_missing_koleo_weight_attr_defaults_to_zero():
    model = _build_dinov2(koleo_weight=0.0).train()
    del model.koleo_weight
    torch.manual_seed(0)
    out = dinov2(model, make_batch("fit"), "fit")
    assert "loss_koleo" not in out
    expected = out["loss_cls"] + model.patch_loss_weight * out["loss_patch"]
    torch.testing.assert_close(out["loss"], expected)


def test_koleo_weight_backprops_to_student_backbone_only():
    base_model = _build_dinov2(koleo_weight=0.0).train()
    koleo_model = _build_dinov2(koleo_weight=0.5).train()
    koleo_model.load_state_dict(base_model.state_dict())

    batch = make_batch("fit")
    torch.manual_seed(3)
    base_model(copy.copy(batch), stage="fit")["loss"].backward()
    torch.manual_seed(3)
    koleo_model(copy.copy(batch), stage="fit")["loss"].backward()

    backbone_diffs = []
    for (name, p_base), (_, p_koleo) in zip(
        base_model.backbone.student.named_parameters(),
        koleo_model.backbone.student.named_parameters(),
        strict=True,
    ):
        assert p_koleo.grad is not None and torch.isfinite(p_koleo.grad).all(), name
        if p_base.grad is not None and not torch.allclose(p_koleo.grad, p_base.grad):
            backbone_diffs.append(name)
    assert backbone_diffs, "KoLeo did not change any backbone.student gradient"

    for head_name in ("cls_head", "patch_head"):
        base_head = getattr(base_model, head_name).student
        koleo_head = getattr(koleo_model, head_name).student
        for p_base, p_koleo in zip(
            base_head.parameters(), koleo_head.parameters(), strict=True
        ):
            if p_base.grad is None:
                assert p_koleo.grad is None
            else:
                torch.testing.assert_close(p_koleo.grad, p_base.grad)

    assert all(p.grad is None for p in koleo_model.backbone.teacher.parameters())


@pytest.mark.parametrize(
    "bad_weight", [-0.1, float("nan"), float("inf"), float("-inf")]
)
def test_invalid_koleo_weight_raises(bad_weight):
    with pytest.raises(ValueError, match="koleo_weight"):
        _build_dinov2(koleo_weight=bad_weight)

    model = _build_dinov2(koleo_weight=0.0).train()
    model.koleo_weight = bad_weight
    with pytest.raises(ValueError, match="koleo_weight"):
        dinov2(model, make_batch("fit"), "fit")


def test_eval_mode_skips_koleo():
    model = _build_dinov2(koleo_weight=0.1).eval()
    with torch.no_grad():
        out = model(make_batch("validate"), stage="validate")
    assert "loss" not in out
    assert "loss_koleo" not in out
    assert "embedding" in out
