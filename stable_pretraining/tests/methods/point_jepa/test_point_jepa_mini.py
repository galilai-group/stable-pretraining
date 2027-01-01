"""Exercise Point-JEPA checkpoint resume through Manager."""

import lightning as pl
import pytest
import torch
from torch.utils.data import DataLoader

import stable_pretraining as spt


pytestmark = pytest.mark.integration


def _fit_point_jepa(
    *,
    callbacks=(),
    ckpt_path=None,
    num_batches=4,
    ema_update_frequency=1,
    **trainer_limits,
):
    model = spt.PointJEPA(
        num_groups=8,
        group_size=8,
        embed_dim=48,
        encoder_depth=1,
        encoder_heads=3,
        predictor_dim=24,
        predictor_depth=1,
        predictor_heads=3,
    )
    model.optim["frequency"] = 2
    points = torch.randn(
        num_batches, 64, 3, generator=torch.Generator().manual_seed(42)
    )
    data = spt.data.DataModule(
        train=DataLoader([{"points": cloud} for cloud in points], batch_size=1)
    )
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        callbacks=[
            spt.TeacherStudentCallback(update_frequency=ema_update_frequency),
            *callbacks,
        ],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        limit_val_batches=0,
        num_sanity_val_steps=0,
        **trainer_limits,
    )
    manager = spt.Manager(
        trainer=trainer,
        module=model,
        data=data,
        seed=42,
        ckpt_path=str(ckpt_path) if ckpt_path is not None else None,
        weights_only=False,
    )
    manager()
    return trainer, model, manager._run_dir / "checkpoints" / "last.ckpt"


def test_point_jepa_two_optimizer_steps():
    """A step-limited run counts optimizer steps after accumulation."""
    trainer, model, _ = _fit_point_jepa(max_steps=2)
    assert trainer.global_step == model.encoder.ema_updates.item() == 2
    assert model.encoder.ema_total_updates.item() == 2


def test_point_jepa_resume():
    """Resume at an epoch boundary with the same planned training schedule."""
    learning_rates = []

    class StopAfterFirstEpoch(pl.Callback):
        def on_train_epoch_end(self, trainer, pl_module):
            # Keep the full schedule configured in both legs.
            trainer.should_stop = True

    class CaptureLR(pl.Callback):
        def on_before_optimizer_step(self, trainer, pl_module, optimizer):
            learning_rates.append(optimizer.param_groups[0]["lr"])

    # As in the shared resume test, step 3 lands between scheduled EMA updates.
    schedule = {"max_epochs": 2, "num_batches": 6, "ema_update_frequency": 2}
    first_trainer, _, checkpoint = _fit_point_jepa(
        callbacks=[CaptureLR(), StopAfterFirstEpoch()], **schedule
    )
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    saved_state = saved["state_dict"]
    assert first_trainer.global_step == saved["global_step"] == 3
    assert saved_state["encoder.ema_updates"].item() == 1
    assert saved_state["encoder.ema_total_updates"].item() == 6

    class CheckRestoredState(pl.Callback):
        def on_train_start(self, trainer, pl_module):
            assert trainer.global_step == 3
            torch.testing.assert_close(pl_module.state_dict(), saved_state)

    resumed_trainer, model, _ = _fit_point_jepa(
        callbacks=[CaptureLR(), CheckRestoredState()],
        ckpt_path=checkpoint,
        **schedule,
    )
    assert resumed_trainer.global_step == 6
    assert model.encoder.ema_updates.item() == 3
    assert model.encoder.ema_total_updates.item() == 6
    assert learning_rates == pytest.approx([1e-5] * 3 + [1e-3] * 3)
    assert not torch.equal(
        model.encoder.teacher.blocks[0].attn.qkv.weight,
        saved_state["encoder.teacher.blocks.0.attn.qkv.weight"],
    )
