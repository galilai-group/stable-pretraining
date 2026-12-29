"""Tests that execute method docstring examples with tiny CPU models."""

from __future__ import annotations

import inspect
import re
import textwrap

import lightning as pl
import pytest
import torch
from timm.models.vision_transformer import VisionTransformer
from torch.utils.data import DataLoader

import stable_pretraining as spt
from stable_pretraining.methods import mae as mae_mod
from stable_pretraining.methods import visreg as visreg_mod
from stable_pretraining.methods.mae import MAE
from stable_pretraining.methods.mae import method as mae_method_mod
from stable_pretraining.methods.visreg import VISReg
from stable_pretraining.methods.visreg import method as visreg_method_mod

pytestmark = pytest.mark.unit


def _extract_example(doc: str, heading: str) -> str:
    match = re.search(
        rf"{re.escape(heading)}::\n\n((?:[ \t]+.*\n|\n)+)",
        doc + "\n",
    )
    assert match, f"missing {heading!r} block in docstring"
    return textwrap.dedent(match.group(1))


def _tiny_vit(img_size: int = 32) -> VisionTransformer:
    return VisionTransformer(
        img_size=img_size,
        patch_size=8,
        embed_dim=16,
        depth=1,
        num_heads=2,
        num_classes=0,
    )


def _tiny_visreg(*args, **kwargs) -> VISReg:
    return VISReg(
        "vit_tiny_patch16_224",
        projector=torch.nn.Linear(192, 16),
        num_projections=16,
    )


def _tiny_mae(*args, **kwargs) -> MAE:
    return MAE(
        model_or_model_name=_tiny_vit(32),
        decoder_embed_dim=16,
        decoder_depth=1,
        decoder_num_heads=2,
        mask_ratio=0.75,
    )


def _recording_visreg_factory(recorded: dict):
    class _RecordingVISReg(VISReg):
        def __call__(self, *args, **kwargs):
            if self.training:
                recorded["args"] = args
                recorded["kwargs"] = kwargs
            return super().__call__(*args, **kwargs)

    def _factory(*args, **kwargs):
        return _RecordingVISReg(
            "vit_tiny_patch16_224",
            projector=torch.nn.Linear(192, 16),
            num_projections=16,
        )

    return _factory


def _patch_method(monkeypatch, mod, name: str, factory) -> None:
    monkeypatch.setattr(spt, name, factory)
    monkeypatch.setattr(spt.methods, name, factory)
    monkeypatch.setattr(mod, name, factory)


def _run_lightning_example(
    code: str,
    loader: DataLoader,
    monkeypatch,
    mod,
    factory,
    name: str,
) -> pl.Trainer:
    real_trainer = pl.Trainer
    created: list[pl.Trainer] = []

    def _trainer_factory(*args, **kwargs):
        t = real_trainer(
            max_steps=1,
            accelerator="cpu",
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        created.append(t)
        return t

    monkeypatch.setattr(pl, "Trainer", _trainer_factory)
    _patch_method(monkeypatch, mod, name, factory)
    exec(code, {"train_loader": loader})
    assert created, "example did not construct pl.Trainer"
    trainer = created[-1]
    assert trainer.global_step == 1
    return trainer


@pytest.mark.parametrize(
    ("doc_target", "expected_local"),
    [(visreg_method_mod, 6), (VISReg, 2)],
)
def test_visreg_example_uses_distinct_local_views(
    monkeypatch, doc_target, expected_local
):
    code = _extract_example(inspect.getdoc(doc_target) or "", "Example")
    code = code.replace("224", "32").replace("96", "16")
    recorded: dict = {}
    _patch_method(
        monkeypatch, visreg_mod, "VISReg", _recording_visreg_factory(recorded)
    )
    ns: dict = {}
    exec(code, ns)

    assert not recorded["args"]
    g_views = recorded["kwargs"]["global_views"]
    l_views = recorded["kwargs"]["local_views"]
    assert len(g_views) == 2
    assert len(l_views) == expected_local
    assert g_views[0] is not g_views[1]
    assert l_views[0] is not l_views[1]
    assert l_views[0].shape[-1] < g_views[0].shape[-1]
    assert ns["output"].loss is None  # eval() call at the end of each example
    assert ns["features"].shape[0] == g_views[0].shape[0]


@pytest.mark.parametrize("batch_layout", ["flat", "wrapped"])
def test_visreg_lightning_example_runs_in_trainer(monkeypatch, batch_layout):
    code = _extract_example(inspect.getdoc(VISReg) or "", "Example with Lightning")
    views = {
        "global_0": {"image": torch.randn(2, 3, 32, 32)},
        "global_1": {"image": torch.randn(2, 3, 32, 32)},
        "local_0": {"image": torch.randn(2, 3, 16, 16)},
    }
    batch = views if batch_layout == "flat" else {"views": views}
    loader = DataLoader([batch], batch_size=None)
    _run_lightning_example(
        code, loader, monkeypatch, visreg_mod, _tiny_visreg, "VISReg"
    )


def test_mae_module_example_runs(monkeypatch):
    code = _extract_example(inspect.getdoc(mae_method_mod) or "", "Example")
    code = code.replace("224", "32")
    _patch_method(monkeypatch, mae_mod, "MAE", _tiny_mae)
    ns: dict = {}
    exec(code, ns)
    assert ns["output"].loss is not None
    assert torch.isfinite(ns["output"].loss)
    assert ns["encoder"] is ns["model"].encoder


def test_mae_lightning_example_runs_in_trainer(monkeypatch):
    code = _extract_example(inspect.getdoc(MAE) or "", "Example with Lightning")
    batch = {"image": torch.randn(2, 3, 32, 32)}
    loader = DataLoader([batch], batch_size=None)
    _run_lightning_example(code, loader, monkeypatch, mae_mod, _tiny_mae, "MAE")
