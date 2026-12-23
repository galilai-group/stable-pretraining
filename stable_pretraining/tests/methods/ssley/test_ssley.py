"""SSL-EY mathematical and framework contract tests."""

from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader
import lightning as pl
import torchmetrics

import stable_pretraining as spt

pytestmark = pytest.mark.unit


def test_reference_value_gradients_and_invariances():
    torch.manual_seed(7)
    x, y = [torch.randn(5, 7, dtype=torch.double, requires_grad=True) for _ in range(2)]
    loss = spt.losses.SSLEYLoss()
    xc, yc = x - x.mean(0), y - y.mean(0)
    c = 2 * xc.T @ yc / 4
    v = (xc.T @ xc + yc.T @ yc) / 4
    reference = -2 * torch.trace(c) + torch.trace(v @ v)
    actual = loss(x, y)
    torch.testing.assert_close(actual, reference)
    for a, b in zip(
        torch.autograd.grad(actual, (x, y)), torch.autograd.grad(reference, (x, y))
    ):
        torch.testing.assert_close(a, b)
    assert torch.autograd.gradcheck(loss, (x, y))
    torch.testing.assert_close(loss(x, y), loss(y, x))
    torch.testing.assert_close(loss(x + 10, y - 5), loss(x, y))
    # One whitened component shared by both views achieves -1.
    z = torch.tensor([[-0.5], [0.5]], dtype=torch.double)
    torch.testing.assert_close(loss(z, z), torch.tensor(-1.0, dtype=torch.double))


@pytest.mark.parametrize(
    "shape1,shape2",
    [((1, 3), (1, 3)), ((4, 3), (3, 3)), ((4, 0), (4, 0)), ((4, 3, 1), (4, 3, 1))],
)
def test_invalid_shapes(shape1, shape2):
    with pytest.raises(ValueError):
        spt.losses.SSLEYLoss()(torch.randn(shape1), torch.randn(shape2))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_and_autocast(dtype):
    x, y = [torch.randn(8, 4).to(dtype).requires_grad_() for _ in range(2)]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = spt.losses.SSLEYLoss()(x, y)
    reference = spt.losses.SSLEYLoss()(x.float(), y.float())
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, reference)
    actual.backward()
    assert torch.isfinite(x.grad).all() and torch.isfinite(y.grad).all()


def _encoder():
    return nn.Sequential(
        nn.Conv2d(3, 4, 3, padding=1), nn.AdaptiveAvgPool2d(1), nn.Flatten()
    )


def _model():
    return spt.SSLEY(encoder_name=_encoder(), projector_dims=(2,))


@pytest.mark.parametrize("layout", ["list", "named", "direct"])
def test_forward_contract(layout):
    model = _model()
    model.log = Mock()
    views = [
        {"image": torch.randn(4, 3, 8, 8), "label": torch.arange(4)} for _ in range(2)
    ]
    batch = {"views": views}
    if layout != "list":
        named = dict(zip(["first", "second"], views))
        batch = {"views": named} if layout == "named" else named
    out = model(batch, stage="fit")
    assert out["embedding"].shape == (8, 4)
    torch.testing.assert_close(out["label"], torch.arange(4).repeat(2))
    out["loss"].backward()
    assert model.backbone[0].weight.grad is not None
    model.eval()
    hook = model.projector.register_forward_hook(
        lambda *args: pytest.fail("projector used in evaluation")
    )
    with torch.no_grad():
        result = model(views[0], stage="validate")
    assert "loss" not in result and result["embedding"].shape == (4, 4)
    hook.remove()
    model.train()
    with pytest.raises(ValueError, match="two views"):
        model(views[0], stage="fit")
    unlabeled = {"views": [{"image": view["image"]} for view in views]}
    assert "label" not in model(unlabeled, stage="fit")


def _run_manager(tmp_path, name, model, max_steps, ckpt_path=None):
    torch.manual_seed(11)
    samples = [
        {"views": [{"image": torch.randn(3, 8, 8)}, {"image": torch.randn(3, 8, 8)}]}
        for _ in range(8)
    ]
    data = spt.data.DataModule(train=DataLoader(samples, batch_size=4))
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_steps=max_steps,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=tmp_path / name,
    )
    # Manager writes its registry into the configured cache directory.
    previous = spt.get_config().cache_dir
    spt.set(cache_dir=str(tmp_path / name))
    try:
        spt.Manager(trainer=trainer, module=model, data=data, ckpt_path=ckpt_path)()
    finally:
        spt.set(cache_dir=previous)
    return trainer


def _constant_lr_model():
    # A constant schedule keeps the LR independent of each run's max_steps.
    model = spt.SSLEY(encoder_name=_encoder(), projector_dims=(2,))
    model.optim = {
        "optimizer": {"type": "AdamW", "lr": 1e-3},
        "scheduler": {"type": "ConstantLR", "factor": 1.0},
    }
    return model


def test_manager_training_checkpoint_and_resume(tmp_path):
    pl.seed_everything(7)
    reference = _constant_lr_model()
    initial = {k: v.clone() for k, v in reference.state_dict().items()}
    _run_manager(tmp_path, "reference", reference, max_steps=4)

    first = _constant_lr_model()
    first.load_state_dict(initial)
    trainer = _run_manager(tmp_path, "first", first, max_steps=2)
    assert trainer.global_step == 2
    assert not torch.equal(initial["backbone.0.weight"], first.backbone[0].weight)
    path = (tmp_path / "ssley.ckpt").resolve()
    trainer.save_checkpoint(path)

    # Resume from the checkpoint in a fresh model and finish the 4-step run.
    resumed = _constant_lr_model()
    trainer = _run_manager(tmp_path, "resumed", resumed, max_steps=4, ckpt_path=path)
    assert trainer.global_step == 4
    for key, value in reference.state_dict().items():
        torch.testing.assert_close(resumed.state_dict()[key], value, msg=key)
    resumed.eval()
    reference.eval()
    batch = {"image": torch.randn(3, 3, 8, 8)}
    torch.testing.assert_close(
        resumed(batch, stage="test")["embedding"],
        reference(batch, stage="test")["embedding"],
    )


def test_ssley_listed_in_type_stub():
    stub = Path(spt.__file__).with_name("__init__.pyi").read_text()
    assert "from .methods.ssley import SSLEY as SSLEY" in stub


def test_tensor_api_matches_reference_and_positional_stage():
    torch.manual_seed(3)
    model = spt.SSLEY(encoder_name=_encoder(), projector_dims=(5,)).double()
    v1, v2 = [torch.randn(6, 3, 8, 8, dtype=torch.double) for _ in range(2)]
    out = model(v1, v2)
    # Train-mode BatchNorm uses batch statistics: re-projecting gives the same rows.
    z1, z2 = (model.projector(model.backbone(v)) for v in (v1, v2))
    xc, yc = z1 - z1.mean(0), z2 - z2.mean(0)
    v = (xc.T @ xc + yc.T @ yc) / 5
    reference = -2 * torch.trace(2 * xc.T @ yc / 5) + torch.trace(v @ v)
    torch.testing.assert_close(out.loss, reference)
    assert out.embedding.shape == (12, 4) and z1.shape == (6, 5)
    model.eval()
    assert model.optim == {"optimizer": {"type": "AdamW", "lr": 1e-3}}
    single = model(v1)
    assert "projection" not in single and single.loss is None
    assert single.embedding.shape == (6, 4)
    # Dict batches accept the stage by keyword or positionally (OnlineProbe).
    model.train()
    model.log = Mock()
    batch = {"views": [{"image": v1}, {"image": v2}]}
    torch.testing.assert_close(model(batch, "fit")["loss"], out.loss)
    torch.testing.assert_close(model(batch, stage="fit")["loss"], out.loss)
    with pytest.raises(ValueError, match="stage"):
        model(batch)


def test_online_probe_fit(tmp_path):
    model = _constant_lr_model()
    probe = spt.callbacks.OnlineProbe(
        model,
        name="linear_probe",
        input="embedding",
        target="label",
        probe=nn.Linear(4, 3),
        loss=nn.CrossEntropyLoss(),
        optimizer={"type": "AdamW", "lr": 1e-3},
        metrics={"top1": torchmetrics.classification.MulticlassAccuracy(3)},
    )
    samples = [
        {
            "views": [
                {"image": torch.randn(3, 8, 8), "label": i % 3},
                {"image": torch.randn(3, 8, 8), "label": i % 3},
            ]
        }
        for i in range(8)
    ]
    data = spt.data.DataModule(train=DataLoader(samples, batch_size=4))
    trainer = pl.Trainer(
        accelerator="cpu",
        max_steps=2,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[probe],
        default_root_dir=tmp_path,
    )
    trainer.fit(model, data)
    assert trainer.global_step == 2
    assert "linear_probe" in model.callbacks_modules
