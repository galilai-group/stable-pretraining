"""SimCo forward-function contract (composable Module) and method-class API."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from torch import nn

import stable_pretraining as spt

pytestmark = pytest.mark.unit


def _composed(backbone: nn.Module, projector: nn.Module, **kwargs) -> spt.Module:
    return spt.Module(
        forward=spt.forward.simco,
        backbone=backbone,
        projector=projector,
        simco_loss=spt.losses.SimCoLoss(),
        **kwargs,
    )


def _model() -> spt.Module:
    model = _composed(
        nn.Linear(4, 6),
        nn.Sequential(nn.Linear(6, 5), nn.ReLU(), nn.Linear(5, 3)),
        optim={"optimizer": {"type": "SGD", "lr": 0.01}},
    )
    model.log_dict = Mock()
    return model


def test_training_contract_and_gradients_do_not_depend_on_labels() -> None:
    torch.manual_seed(17)
    model = _model().train()
    views = [{"image": torch.randn(3, 4), "label": torch.arange(3)} for _ in range(2)]
    output = model({"views": views}, stage="fit")
    assert output["embedding"].shape == (6, 6)
    assert output["label"].tolist() == [0, 1, 2, 0, 1, 2]
    parameters = list(model.parameters())
    gradients = torch.autograd.grad(output["loss"], parameters)
    for view in views:
        view["label"] = torch.full((3,), 99)
    changed = model({"views": views}, stage="fit")
    changed_gradients = torch.autograd.grad(changed["loss"], parameters)
    torch.testing.assert_close(output["loss"], changed["loss"])
    for original, replacement in zip(gradients, changed_gradients):
        assert torch.isfinite(original).all()
        torch.testing.assert_close(original, replacement)
    assert any(gradient.norm() > 0 for gradient in gradients)


def test_evaluation_bypasses_projector_and_preserves_sample_metadata() -> None:
    model = _model().eval()
    model.projector.forward = Mock(
        side_effect=AssertionError("Projector used at evaluation")
    )
    image = torch.randn(3, 4)
    indices = torch.tensor([2, 0, 1])
    output = model(
        {"image": image, "label": torch.arange(3), "sample_idx": indices},
        stage="validate",
    )
    torch.testing.assert_close(output["embedding"], model.backbone(image))
    torch.testing.assert_close(output["sample_idx"], indices)
    assert "loss" not in output
    model.projector.forward.assert_not_called()


@pytest.mark.parametrize("key", ["label", "sample_idx"])
@pytest.mark.parametrize("both_none", [False, True])
def test_missing_or_none_metadata_is_omitted(key: str, both_none: bool) -> None:
    model = _model().train()
    views = [{"image": torch.randn(3, 4)} for _ in range(2)]
    views[0][key] = None
    if both_none:
        views[1][key] = None
    output = model({"views": views}, stage="fit")
    assert key not in output
    assert torch.isfinite(output["loss"])
    output["loss"].backward()


def test_evaluation_omits_none_metadata() -> None:
    output = _model().eval()(
        {"image": torch.randn(3, 4), "label": None, "sample_idx": None},
        stage="validate",
    )
    assert set(output) == {"embedding"}


def test_training_preserves_sample_indices_for_both_views() -> None:
    views = [
        {"image": torch.randn(3, 4), "sample_idx": torch.tensor([4, 2, 9])}
        for _ in range(2)
    ]
    output = _model().train()({"views": views}, stage="fit")
    assert output["sample_idx"].tolist() == [4, 2, 9, 4, 2, 9]


@pytest.mark.parametrize("key", ["label", "sample_idx"])
@pytest.mark.parametrize("populated_view", [0, 1])
@pytest.mark.parametrize("explicit_none", [False, True])
def test_rejects_partially_populated_metadata(
    key: str, populated_view: int, explicit_none: bool
) -> None:
    views = [{"image": torch.randn(3, 4)} for _ in range(2)]
    views[populated_view][key] = torch.arange(3)
    if explicit_none:
        views[1 - populated_view][key] = None
    with pytest.raises(ValueError, match=key):
        _model()({"views": views}, stage="fit")


@pytest.mark.parametrize("key", ["label", "sample_idx"])
@pytest.mark.parametrize(
    "invalid",
    [torch.arange(2), torch.tensor(0), torch.zeros(3, 2), [0, 1, 2]],
    ids=["wrong_batch_size", "scalar", "mismatched_shape", "not_tensor"],
)
def test_rejects_inconsistent_metadata(key: str, invalid: object) -> None:
    views = [
        {"image": torch.randn(3, 4), key: torch.arange(3)},
        {"image": torch.randn(3, 4), key: invalid},
    ]
    with pytest.raises(ValueError, match=key):
        _model()({"views": views}, stage="fit")


def test_forward_function_and_method_class_agree() -> None:
    model = _model().train()
    batch = {"views": [{"image": torch.randn(3, 4)} for _ in range(2)]}
    actual = model(batch, stage="fit")
    expected = spt.forward.simco(model, batch, stage="fit")
    torch.testing.assert_close(actual["loss"], expected["loss"])


@pytest.mark.parametrize("view_count", [1, 3])
def test_rejects_wrong_view_count(view_count: int) -> None:
    with pytest.raises(ValueError, match="exactly 2 views"):
        _model()(
            {"views": [{"image": torch.randn(3, 4)} for _ in range(view_count)]},
            stage="fit",
        )


def test_backbone_and_projector_both_receive_default_optimizer_updates() -> None:
    torch.manual_seed(9)
    model = _composed(nn.Linear(4, 6), nn.Linear(6, 5))
    model.log_dict = Mock()
    model._trainer = SimpleNamespace(estimated_stepping_batches=2)
    optimizers, _ = model.configure_optimizers()
    optimizer = optimizers[0]
    optimized = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }
    assert optimized == {id(parameter) for parameter in model.parameters()}
    before = {
        name: parameter.detach().clone() for name, parameter in model.named_parameters()
    }
    optimizer.zero_grad()
    output = model(
        {"views": [{"image": torch.randn(3, 4)} for _ in range(2)]}, stage="fit"
    )
    output["loss"].backward()
    for component in (model.backbone, model.projector):
        gradients = [parameter.grad for parameter in component.parameters()]
        assert all(
            gradient is not None and torch.isfinite(gradient).all()
            for gradient in gradients
        )
        assert any(gradient.norm() > 0 for gradient in gradients)
    optimizer.step()
    for prefix, component in (
        ("backbone", model.backbone),
        ("projector", model.projector),
    ):
        assert any(
            not torch.equal(parameter.detach(), before[f"{prefix}.{name}"])
            for name, parameter in component.named_parameters()
        )
    assert not hasattr(model, "momentum_encoder")
    assert not hasattr(model, "queue")


def test_public_exports_and_temperature_defaults() -> None:
    from stable_pretraining.losses import SimCoLoss
    from stable_pretraining.methods import SimCo

    assert spt.SimCo is SimCo
    model = SimCo(
        encoder_name=_TinyEncoder(),
        projector_dims=(5, 3),
        intra_temperature=0.2,
        inter_temperature=0.7,
    )
    assert isinstance(model.simco_loss, SimCoLoss)
    assert model.simco_loss.intra_temperature == 0.2
    assert model.simco_loss.inter_temperature == 0.7
    default = SimCo(encoder_name=_TinyEncoder())
    assert default.simco_loss.intra_temperature == 0.1
    assert default.simco_loss.inter_temperature == 1.0


# --- method class (canonical API) ------------------------------------------


class _TinyEncoder(nn.Module):
    """Conv + global pooling: images [B, 3, H, W] -> features [B, 6]."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 6, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x).mean(dim=(2, 3))


def _simco_class(**kwargs) -> "spt.SimCo":
    torch.manual_seed(0)
    model = spt.SimCo(encoder_name=_TinyEncoder(), projector_dims=(5, 3), **kwargs)
    model.log_dict = Mock()
    return model


def _image_batch(n: int = 4) -> dict:
    return {
        "views": [
            {"image": torch.randn(n, 3, 8, 8), "label": torch.arange(n)}
            for _ in range(2)
        ]
    }


def test_class_builds_linear_relu_linear_projector() -> None:
    model = _simco_class()
    assert model.embed_dim == 6
    layers = list(model.projector)
    assert [type(layer) for layer in layers] == [nn.Linear, nn.ReLU, nn.Linear]
    assert (layers[0].in_features, layers[0].out_features) == (6, 5)
    assert (layers[2].in_features, layers[2].out_features) == (5, 3)
    with pytest.raises(ValueError, match="projector_dims"):
        spt.SimCo(encoder_name=_TinyEncoder(), projector_dims=(8, 8, 8))


def test_class_tensor_forward_matches_float64_reference() -> None:
    model = _simco_class(intra_temperature=0.2, inter_temperature=0.5).double()
    v1 = torch.randn(5, 3, 8, 8, dtype=torch.float64)
    v2 = torch.randn(5, 3, 8, 8, dtype=torch.float64)
    out = model(v1, v2)
    h1, h2 = model.backbone(v1), model.backbone(v2)
    z1 = F.normalize(model.projector(h1), dim=1)
    z2 = F.normalize(model.projector(h2), dim=1)

    def one_direction(q, k):
        sim = q @ k.T
        p_alpha = torch.softmax(sim / 0.2, dim=1).diagonal()
        p_beta = torch.softmax(sim / 0.5, dim=1).diagonal()
        weight = ((1 - p_beta) / (1 - p_alpha)).detach()
        return (weight * -torch.log(p_alpha)).mean()

    expected = (one_direction(z1, z2) + one_direction(z2, z1)) / 2
    torch.testing.assert_close(out.loss, expected, rtol=1e-10, atol=1e-12)
    params = list(model.parameters())
    grads = torch.autograd.grad(out.loss, params, retain_graph=True)
    expected_grads = torch.autograd.grad(expected, params)
    for actual, reference in zip(grads, expected_grads):
        torch.testing.assert_close(actual, reference, rtol=1e-9, atol=1e-12)
    assert out.embedding.shape == (10, 6)
    assert "projection" not in out


def test_class_eval_single_view_returns_embedding_only() -> None:
    model = _simco_class().eval()
    image = torch.randn(4, 3, 8, 8)
    out = model(image)
    torch.testing.assert_close(out.embedding, model.backbone(image))
    assert "projection" not in out
    assert out.loss is None


def test_class_batch_dict_dispatch_keyword_and_positional_stage() -> None:
    model = _simco_class().train()
    batch = _image_batch()
    by_keyword = model(batch, stage="fit")
    by_position = model(batch, "fit")
    expected = spt.forward.simco(model, batch, "fit")
    torch.testing.assert_close(by_keyword["loss"], expected["loss"])
    torch.testing.assert_close(by_position["loss"], expected["loss"])
    assert by_position["embedding"].shape == (8, 6)
    model.log_dict.assert_called()
    with pytest.raises(ValueError, match="stage"):
        model(batch)


def test_class_trains_with_manager_and_online_probe(tmp_path) -> None:
    import lightning as pl
    import torchmetrics
    from torch.utils.data import DataLoader, Dataset

    class _TwoViews(Dataset):
        def __len__(self) -> int:
            return 16

        def __getitem__(self, idx: int) -> dict:
            g = torch.Generator().manual_seed(idx)
            return {
                "views": [
                    {"image": torch.randn(3, 8, 8, generator=g), "label": idx % 2}
                    for _ in range(2)
                ]
            }

    class _OneView(Dataset):
        def __len__(self) -> int:
            return 8

        def __getitem__(self, idx: int) -> dict:
            return {"image": torch.randn(3, 8, 8), "label": idx % 2}

    torch.manual_seed(0)
    model = spt.SimCo(encoder_name=_TinyEncoder(), projector_dims=(5, 3))
    model.optim = {
        "optimizer": {"type": "SGD", "lr": 0.1},
        "scheduler": {"type": "ConstantLR", "factor": 1.0},
    }
    before = model.backbone.conv.weight.detach().clone()
    probe = spt.callbacks.OnlineProbe(
        model,
        name="linear_probe",
        input="embedding",
        target="label",
        probe=nn.Linear(6, 2),
        loss=nn.CrossEntropyLoss(),
        metrics={"top1": torchmetrics.classification.MulticlassAccuracy(2)},
    )
    trainer = pl.Trainer(
        max_steps=2,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        limit_val_batches=1,
        default_root_dir=str(tmp_path),
        callbacks=[probe],
    )
    data = spt.data.DataModule(
        train=DataLoader(_TwoViews(), batch_size=8, drop_last=True),
        val=DataLoader(_OneView(), batch_size=4),
    )
    spt.Manager(trainer=trainer, module=model, data=data)()
    assert trainer.global_step == 2
    assert not torch.equal(before, model.backbone.conv.weight)
