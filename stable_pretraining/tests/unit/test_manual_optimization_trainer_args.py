"""Behavior lock for manual-opt modules with Trainer-level clip / accumulation.

Manual-optimization modules must accept Trainer-level ``gradient_clip_val`` /
``accumulate_grad_batches`` when launched via ``Manager``.

A vanilla Lightning ``Trainer`` *rejects* these two arguments when the module
uses manual optimization (``automatic_optimization = False``) — its
``_verify_manual_optimization_support`` validator raises before training
starts. Every ``spt.Module`` is manual-opt, so something has to defuse that
validation while still honoring the requested clip value and accumulation.

Historically that was a global monkey-patch on Lightning's validator. The
clean replacement strips-and-stashes the two values inside ``Manager`` right
before ``trainer.fit()``. **This test is deliberately mechanism-agnostic**: it
exercises the supported ``Manager`` entry point end-to-end and asserts the
observable outcome, so it passes identically whether the stashing is done by
the old patch or by ``Manager`` itself. Do not rewrite it to call a specific
implementation — its value is that it spans the change.

The internal contract it locks:

* ``trainer.gradient_clip_val`` is cleared to ``None`` (so Lightning's
  validator does not raise) and the original value moves to
  ``trainer.gradient_clip_val_``.
* ``trainer.accumulate_grad_batches`` is reset to ``1`` and the original moves
  to ``trainer.accumulate_grad_batches_``.
* ``Module.on_train_start`` reads those ``*_`` attributes back, so the single
  optimizer ends up with the requested clip value and step frequency.
* Training actually runs (``global_step`` advances) — i.e. ``fit`` did not
  crash on the manual-opt validation.
"""

from types import SimpleNamespace

import lightning as pl
import pytest
import torch
import torch.nn as nn
from lightning.pytorch.plugins.precision import MixedPrecision
from torch.utils.data import DataLoader, Dataset

import stable_pretraining as spt
from stable_pretraining import _fast
from stable_pretraining.optim import create_optimizer
from stable_pretraining.manager import Manager


class _DictDataset(Dataset):
    """Tiny dict-batch dataset (``spt.Module`` requires dict batches)."""

    def __init__(self, n: int = 16):
        self.x = torch.randn(n, 4)
        self.y = torch.randint(0, 2, (n,))

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return {"image": self.x[i], "label": self.y[i]}


class _DictDataModule(pl.LightningDataModule):
    def __init__(self, batch_size: int = 4):
        super().__init__()
        self.batch_size = batch_size

    def train_dataloader(self):
        return DataLoader(_DictDataset(), batch_size=self.batch_size, shuffle=False)


def _forward(self, batch, stage):
    emb = self.backbone(batch["image"])
    out = {"embedding": emb, "label": batch["label"]}
    if stage == "fit":
        out["loss"] = emb.pow(2).mean()
    return out


def _make_module():
    return spt.Module(
        forward=_forward,
        hparams={},
        backbone=nn.Linear(4, 8),
        optim={
            "optimizer": {"type": "SGD", "lr": 0.1},
            "scheduler": {"type": "ConstantLR"},
            "interval": "step",
        },
    )


def _stub_manager_io(manager, monkeypatch):
    """Silence the side-effecting bits of ``Manager.__call__`` so the test is hermetic.

    Stubs wandb / loggers / signal-printing. We intentionally do NOT stub
    ``trainer.fit`` — the real fit is what triggers Lightning's manual-opt
    validation, which is the whole point of the test.
    """
    monkeypatch.setattr(manager, "init_and_sync_wandb", lambda: None)
    monkeypatch.setattr(manager, "_inject_registry_logger", lambda: None)
    monkeypatch.setattr(manager, "_configure_checkpointing", lambda: None)
    monkeypatch.setattr(
        "stable_pretraining.manager.print_logger_info", lambda *a, **kw: None
    )
    monkeypatch.setattr(
        "stable_pretraining.manager.print_signal_info", lambda *a, **kw: None
    )


@pytest.mark.unit
class TestManualOptTrainerArgs:
    """Trainer-level clip/accumulation must survive a manual-opt ``Manager`` run."""

    def test_clip_and_accumulate_are_stashed_and_honored(self, tmp_path, monkeypatch):
        clip_val = 1.0
        accumulate = 2

        trainer = pl.Trainer(
            max_epochs=1,
            accelerator="cpu",
            devices=1,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            gradient_clip_val=clip_val,
            gradient_clip_algorithm="norm",
            accumulate_grad_batches=accumulate,
            default_root_dir=str(tmp_path),
        )
        module = _make_module()
        data = _DictDataModule(batch_size=4)

        manager = spt.Manager(trainer=trainer, module=module, data=data, seed=0)
        _stub_manager_io(manager, monkeypatch)

        # Must NOT raise Lightning's manual-optimization validation error.
        manager()

        # --- the stash/clear contract that Module.on_train_start relies on ---
        assert trainer.gradient_clip_val is None
        assert getattr(trainer, "gradient_clip_val_", None) == clip_val
        assert getattr(trainer, "gradient_clip_algorithm_", None) is not None
        assert trainer.accumulate_grad_batches == 1
        assert getattr(trainer, "accumulate_grad_batches_", None) == accumulate

        # --- the values were actually resolved onto the single optimizer ---
        resolved_module = manager.instantiated_module
        names = list(resolved_module._optimizer_index_to_name.values())
        assert len(names) == 1, names
        name = names[0]
        assert resolved_module._optimizer_gradient_clip_val[name] == clip_val
        assert resolved_module._optimizer_frequencies[name] == accumulate

        # --- training actually happened (fit didn't crash on validation) ---
        assert trainer.global_step >= 1

    # ------------------------------------------------------------------
    # Fast, direct unit tests of the strip/stash logic itself (no fit).
    # ------------------------------------------------------------------

    @staticmethod
    def _run_prepare(automatic_optimization, **trainer_attrs):
        attrs = {
            "gradient_clip_val": None,
            "gradient_clip_algorithm": "norm",
            "accumulate_grad_batches": 1,
        }
        attrs.update(trainer_attrs)
        trainer = SimpleNamespace(**attrs)
        fake = SimpleNamespace(
            instantiated_module=SimpleNamespace(
                automatic_optimization=automatic_optimization
            ),
            _trainer=trainer,
        )
        Manager._prepare_manual_optimization(fake)
        return trainer

    def test_unit_strips_and_stashes_for_manual_opt(self):
        t = self._run_prepare(
            automatic_optimization=False,
            gradient_clip_val=1.5,
            gradient_clip_algorithm="value",
            accumulate_grad_batches=4,
        )
        assert t.gradient_clip_val is None
        assert t.gradient_clip_val_ == 1.5
        assert t.gradient_clip_algorithm_ == "value"
        assert t.accumulate_grad_batches == 1
        assert t.accumulate_grad_batches_ == 4

    def test_unit_noop_for_automatic_opt(self):
        """Automatic-optimization modules must be left untouched.

        Lightning applies clip/accumulation itself for them.
        """
        t = self._run_prepare(
            automatic_optimization=True,
            gradient_clip_val=1.5,
            accumulate_grad_batches=4,
        )
        assert t.gradient_clip_val == 1.5  # untouched
        assert t.accumulate_grad_batches == 4  # untouched
        assert not hasattr(t, "gradient_clip_val_")
        assert not hasattr(t, "accumulate_grad_batches_")

    def test_unit_noop_when_nothing_set(self):
        t = self._run_prepare(automatic_optimization=False)
        assert t.gradient_clip_val is None
        assert t.accumulate_grad_batches == 1
        assert not hasattr(t, "gradient_clip_val_")
        assert not hasattr(t, "accumulate_grad_batches_")

    def test_unit_clip_val_zero_is_not_stripped(self):
        """``gradient_clip_val == 0`` means "no clipping" and must not be stashed.

        Lightning does not reject it, so we leave it (mirrors the ``> 0`` guard).
        """
        t = self._run_prepare(
            automatic_optimization=False,
            gradient_clip_val=0,
            accumulate_grad_batches=2,
        )
        assert t.gradient_clip_val == 0  # untouched
        assert not hasattr(t, "gradient_clip_val_")
        # accumulation still handled independently
        assert t.accumulate_grad_batches == 1
        assert t.accumulate_grad_batches_ == 2

    def test_defaults_untouched_when_not_set(self, tmp_path, monkeypatch):
        """A manual-opt run with nothing requested is unaffected.

        The stash attributes are never created.
        """
        trainer = pl.Trainer(
            max_epochs=1,
            accelerator="cpu",
            devices=1,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            default_root_dir=str(tmp_path),
        )
        module = _make_module()
        data = _DictDataModule(batch_size=4)

        manager = spt.Manager(trainer=trainer, module=module, data=data, seed=0)
        _stub_manager_io(manager, monkeypatch)
        manager()

        # Lightning's defaults: no clipping, accumulate every step.
        assert trainer.gradient_clip_val is None
        assert trainer.accumulate_grad_batches == 1
        assert trainer.global_step >= 1


@pytest.mark.unit
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize(
    "algorithm, enabled, moved",
    [("norm", True, 1.0), ("value", True, 2.0), ("value", False, 3.0)],
)
def test_clipping_ignores_the_amp_loss_scale(
    algorithm, enabled, moved, fused, tmp_path, monkeypatch
):
    """16-mixed clips unscaled gradients; only an enabled scaler skips a step."""

    def forward(self, batch, stage):
        return {"loss": self.backbone(batch["x"]).sum()}  # weight gradient == x

    backbone = nn.Linear(4, 1, bias=False)
    nn.init.zeros_(backbone.weight)
    batches = [{"x": torch.full((1, 4), v)} for v in (3.0, float("inf"), 3.0)]
    scaler = torch.amp.GradScaler("cpu", init_scale=1024, enabled=enabled)
    trainer = pl.Trainer(
        max_epochs=1,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        gradient_clip_val=1.0,
        gradient_clip_algorithm=algorithm,
        plugins=MixedPrecision("16-mixed", "cpu", scaler),
        default_root_dir=str(tmp_path),
    )
    module = spt.Module(
        forward=forward,
        hparams={},
        backbone=backbone,
        optim={
            "optimizer": {"type": "SGD", "lr": 1.0, "fused": fused},
            "scheduler": {"type": "ConstantLR", "factor": 1.0},
        },
    )
    data = spt.data.DataModule(train=DataLoader(batches, batch_size=None))
    manager = spt.Manager(trainer=trainer, module=module, data=data, seed=0)
    _stub_manager_io(manager, monkeypatch)
    manager()

    torch.testing.assert_close(backbone.weight, torch.full((1, 4), -moved))
    # an enabled scaler backs off after the inf batch; a disabled one reports 1
    assert scaler.get_scale() == (512 if enabled else 1)


def _train_clipped(tmp_path, monkeypatch, optimizer, **trainer_args):
    """Train a linear layer with gradients clipped to 0.1; return module and moves."""
    torch.manual_seed(0)
    backbone = nn.Linear(4, 4, bias=False)
    start = backbone.weight.detach().clone()

    def forward(self, batch, stage):
        return {"loss": self.backbone(batch["x"]).square().mean()}

    module = spt.Module(
        forward=forward,
        hparams={},
        backbone=backbone,
        optim={
            "optimizer": optimizer,
            "scheduler": {"type": "ConstantLR", "factor": 1},
        },
    )
    batches = [{"x": torch.randn(8, 4)} for _ in range(2)]
    trainer = pl.Trainer(
        max_epochs=1,
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        gradient_clip_val=0.1,
        default_root_dir=str(tmp_path),
        **trainer_args,
    )
    data = spt.data.DataModule(train=DataLoader(batches, batch_size=None))
    manager = spt.Manager(trainer=trainer, module=module, data=data, seed=0)
    _stub_manager_io(manager, monkeypatch)
    manager()
    assert trainer.global_step == 2
    return trainer, (backbone.weight.detach().cpu() - start).norm()


@pytest.mark.unit
@pytest.mark.parametrize("type_", ["SGD", "AdamW"])
def test_fused_optimizers_are_clipped(type_, tmp_path, monkeypatch):
    """Automatic speedups make optimizers fused, which Lightning refuses to clip."""
    moves = []
    for fused in (False, True):
        optimizer = {"type": type_, "lr": 1.0, "fused": fused}
        trainer, move = _train_clipped(
            tmp_path,
            monkeypatch,
            optimizer,
            accelerator="cpu",
            precision="bf16-mixed",
        )
        moves.append(move)
        # a gradient scaler still has to know that the optimizer is fused
        supports = getattr(trainer.optimizers[0], "_step_supports_amp_scaling", False)
        assert supports is fused
    torch.testing.assert_close(*moves)
    if type_ == "SGD":
        assert 0 < moves[1] <= 0.2 + 1e-5  # two steps of at most 0.1


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("precision", [None, "16-mixed", "bf16-mixed", "32-true"])
def test_clipping_with_the_default_speedups_on_a_gpu(precision, tmp_path, monkeypatch):
    """The optimizer that the user gets by default is fused, and is clipped."""
    monkeypatch.setattr(_fast, "_ENABLED", False)
    chosen = {} if precision is None else {"precision": precision}
    optimizer = {"type": "SGD", "lr": 1.0}
    trainer, move = _train_clipped(
        tmp_path, monkeypatch, optimizer, accelerator="gpu", **chosen
    )
    assert trainer.optimizers[0].param_groups[0]["fused"]
    assert 0 < move <= 0.2 + 1e-4


class _LightningClips(pl.LightningModule):
    """A plain Lightning module, whose gradients Lightning clips itself."""

    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(4, 1)

    def training_step(self, batch, batch_idx):
        return self.layer(batch["x"]).square().mean()

    def configure_optimizers(self):
        self.fused_allowed = _fast.enabled()
        return create_optimizer(self.parameters(), {"type": "SGD", "lr": 0.1})


@pytest.mark.unit
@pytest.mark.parametrize("clip", [None, 1.0])
def test_plain_lightning_modules_get_no_fused_optimizer_if_clipped(
    clip, tmp_path, monkeypatch
):
    """Lightning refuses to clip fused optimizers, so spt must not choose one."""
    monkeypatch.setattr(_fast, "_ENABLED", True)
    trainer = pl.Trainer(
        max_epochs=1,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        gradient_clip_val=clip,
        default_root_dir=str(tmp_path),
    )
    module = _LightningClips()
    batches = DataLoader([{"x": torch.randn(8, 4)}], batch_size=None)
    data = spt.data.DataModule(train=batches)
    manager = spt.Manager(trainer=trainer, module=module, data=data, seed=0)
    _stub_manager_io(manager, monkeypatch)
    manager()
    assert trainer.global_step == 1
    assert module.fused_allowed is (clip is None)
