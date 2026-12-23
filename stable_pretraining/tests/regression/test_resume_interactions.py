"""Full-state restart agrees with uninterrupted training at an epoch boundary."""

import lightning as pl
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

import stable_pretraining as spt
from stable_pretraining.callbacks.queue import OnlineQueue

from ._interaction_helpers import (
    _Trace,
    _assert_tree_close,
    _model,
    _probe,
    _run,
    _snapshot,
)

pytestmark = [pytest.mark.regression, pytest.mark.usefixtures("interaction_runtime")]


class _StopAfterEpoch(pl.Callback):
    """Keep the planned training horizon unchanged while stopping the first leg."""

    def on_train_epoch_end(self, trainer, pl_module):
        trainer.should_stop = True


def _components(before_step):
    module = _model(frequency=2, teacher=True, adam=True)
    trace = _Trace()
    callbacks = [
        _probe(module, frequency=3),
        OnlineQueue("embedding", 5, dim=3, verbose=False),
        spt.callbacks.TeacherStudentCallback(
            update_frequency=2, update_after_backward=before_step, verbose=False
        ),
        trace,
    ]
    return module, callbacks, trace


@pytest.mark.parametrize("before_step", [False, True])
def test_restart_restores_model_optimizers_schedulers_teacher_and_callbacks(
    tmp_path, before_step
):
    reference, callbacks, expected = _components(before_step)
    full_trainer = _run(reference, callbacks, max_epochs=3)

    interrupted, callbacks, first = _components(before_step)
    first_trainer = _run(interrupted, [*callbacks, _StopAfterEpoch()], max_epochs=3)
    assert first_trainer.global_step == 3
    assert first.batches_seen == 6
    _assert_tree_close(first.epochs[0], expected.epochs[0])
    checkpoint = tmp_path / "restart.ckpt"
    first_trainer.save_checkpoint(checkpoint)
    saved = torch.load(checkpoint, weights_only=False)
    assert len(saved["optimizer_states"]) == len(saved["lr_schedulers"]) == 2
    assert all(state["state"] for state in saved["optimizer_states"])
    assert saved["callbacks"][first.state_key]["batches_seen"] == 6
    assert any("ordered_queue_embedding" in key for key in saved["state_dict"])

    resumed, callbacks, second = _components(before_step)
    with torch.no_grad():
        for parameter in resumed.backbone.parameters():
            parameter.add_(10)
    resumed_trainer = _run(resumed, callbacks, max_epochs=3, ckpt_path=checkpoint)

    _assert_tree_close(second.start, first.epochs[0])
    assert second.restored_batches == 6
    assert second.batches_seen == expected.batches_seen == 18
    assert len(second.batches) == 12
    for actual, wanted in zip(second.batches, expected.batches[6:]):
        _assert_tree_close(actual, wanted)
    _assert_tree_close(
        _snapshot(resumed_trainer, resumed), _snapshot(full_trainer, reference)
    )
    assert resumed_trainer.current_epoch == full_trainer.current_epoch == 3
    assert resumed_trainer.global_step == full_trainer.global_step == 9
    for key in ("train/probe_loss_epoch", "eval/probe_accuracy"):
        _assert_tree_close(
            resumed_trainer.callback_metrics[key], full_trainer.callback_metrics[key]
        )


# ---------------------------------------------------------------------------
# Method-specific tests: a real method class trained through spt.Manager.
# The tests above use a toy module to check the general resume machinery.
# ---------------------------------------------------------------------------

# PolyView: 3 steps per epoch, _PV_VIEWS * _PV_BATCH = 12 rows per step.
_PV_VIEWS, _PV_SAMPLES, _PV_BATCH = 3, 12, 4


def _poly_view_data() -> spt.data.DataModule:
    generator = torch.Generator().manual_seed(23)
    images = torch.randn(_PV_SAMPLES, _PV_VIEWS, 3, 8, 8, generator=generator)
    labels = torch.arange(_PV_SAMPLES) % 2
    train = [
        {
            "views": [
                {"image": images[i, v], "label": labels[i]} for v in range(_PV_VIEWS)
            ]
        }
        for i in range(_PV_SAMPLES)
    ]
    val = [{"image": images[i, 0], "label": labels[i]} for i in range(_PV_BATCH)]
    return spt.data.DataModule(
        train=DataLoader(train, batch_size=_PV_BATCH, shuffle=False),
        val=DataLoader(val, batch_size=_PV_BATCH, shuffle=False),
    )


def _poly_view() -> spt.PolyView:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(31)
        # BatchNorm in the backbone so training goes through the one-call
        # encoding path where its statistics span all views.
        backbone = nn.Sequential(
            nn.Conv2d(3, 4, 3, padding=1),
            nn.BatchNorm2d(4),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        module = spt.PolyView(
            encoder_name=backbone, projector_dims=(8, 4), temperature=0.5
        )
    module.optim = {
        "optimizer": {"type": "SGD", "lr": 0.05, "momentum": 0.9},
        "scheduler": {"type": "ExponentialLR", "gamma": 0.9},
        "interval": "step",
    }
    return module


def test_poly_view_resume_matches_uninterrupted(tmp_path):
    # Reference: train 2 epochs without interruption.
    steps_per_epoch = _PV_SAMPLES // _PV_BATCH
    reference, expected = _poly_view(), _Trace()
    full_trainer = _run(reference, [expected], max_epochs=2, data=_poly_view_data())
    assert full_trainer.global_step == 2 * steps_per_epoch
    full_loss = full_trainer.callback_metrics["fit/loss_epoch"]
    assert torch.isfinite(full_loss)

    # First leg: stop after 1 epoch, check it matches the reference, and save.
    interrupted, first = _poly_view(), _Trace()
    first_trainer = _run(
        interrupted, [first, _StopAfterEpoch()], max_epochs=2, data=_poly_view_data()
    )
    assert first_trainer.global_step == steps_per_epoch
    _assert_tree_close(first.epochs[0], expected.epochs[0])
    checkpoint = tmp_path / "poly_view.ckpt"
    first_trainer.save_checkpoint(checkpoint)

    # Resume a perturbed fresh model, so matching proves the checkpoint loaded.
    resumed, second = _poly_view(), _Trace()
    with torch.no_grad():
        for parameter in resumed.backbone.parameters():
            parameter.add_(10)
    resumed_trainer = _run(
        resumed, [second], max_epochs=2, ckpt_path=checkpoint, data=_poly_view_data()
    )

    # Resumed run starts at the checkpoint and ends where the reference ends.
    _assert_tree_close(second.start, first.epochs[0])
    _assert_tree_close(
        _snapshot(resumed_trainer, resumed), _snapshot(full_trainer, reference)
    )
    assert resumed_trainer.global_step == full_trainer.global_step
    torch.testing.assert_close(
        resumed_trainer.callback_metrics["fit/loss_epoch"], full_loss
    )
