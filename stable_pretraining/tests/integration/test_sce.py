import lightning as pl
import torch
import torch.nn as nn
import pytest
import stable_pretraining as spt

from torch.utils.data import DataLoader, Dataset
from torchmetrics.classification import MulticlassAccuracy
from stable_pretraining.methods.sce import SCE
from stable_pretraining.callbacks.teacher_student import TeacherStudentCallback

pytestmark = pytest.mark.integration


class TinyDataset(Dataset):
    """Synthetic two-view dataset for SCE integration tests."""

    def __len__(self):
        return 8

    def __getitem__(self, index):
        return {
            "view1": torch.randn(3, 32, 32),
            "view2": torch.randn(3, 32, 32),
        }


def make_backbone():
    """Small CNN to keep integration tests fast."""
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(16, 64),
    )


def make_model(optim=None):
    model = SCE(
        encoder_name=make_backbone(),
        projector_dims=(64, 32),
        queue_length=16,
    )
    if optim is not None:
        model.optim = optim
    return model


@pytest.mark.unit
def test_sce_forward_and_queue():
    model = make_model()

    batch = {
        "view1": torch.randn(2, 3, 32, 32),
        "view2": torch.randn(2, 3, 32, 32),
    }

    assert model.queue.get().shape == (0, 32)

    output = model(batch, stage="fit")

    assert output["queries"].shape == (2, 32)
    assert output["keys"].shape == (2, 32)
    assert torch.isfinite(output["loss"])

    # The forward function should update the queue automatically.
    assert model.queue.get().shape == (2, 32)

    # A second batch should append two more keys.
    output2 = model(batch, stage="fit")

    assert torch.isfinite(output2["loss"])
    assert model.queue.get().shape == (4, 32)


def test_sce_lightning_training():
    torch.manual_seed(42)

    model = make_model(optim={"optimizer": {"type": "AdamW", "lr": 1e-3}})

    student_before = model.projector.student[0].weight.detach().clone()
    teacher_before = model.projector.teacher[0].weight.detach().clone()

    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_steps=3,
        callbacks=[TeacherStudentCallback()],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )

    trainer.fit(
        model,
        train_dataloaders=DataLoader(TinyDataset(), batch_size=2),
    )

    student_after = model.projector.student[0].weight.detach()
    teacher_after = model.projector.teacher[0].weight.detach()

    assert trainer.global_step == 3
    assert model.queue.get().shape == (6, 32)
    assert not torch.equal(student_before, student_after)
    assert not torch.equal(teacher_before, teacher_after)
    assert not model.projector.teacher[0].weight.requires_grad


@pytest.mark.unit
def test_sce_checkpoint_state():
    torch.manual_seed(42)

    model = make_model()

    # Populate the queue through normal training forwards.
    for _ in range(3):
        batch = {
            "view1": torch.randn(2, 3, 32, 32),
            "view2": torch.randn(2, 3, 32, 32),
        }
        model(batch, stage="fit")

    assert model.queue.get().shape == (6, 32)

    saved_state = model.state_dict()

    restored = make_model()
    restored.load_state_dict(saved_state)

    assert torch.allclose(model.queue.get(), restored.queue.get())
    assert torch.allclose(
        model.projector.student[0].weight,
        restored.projector.student[0].weight,
    )
    assert torch.allclose(
        model.projector.teacher[0].weight,
        restored.projector.teacher[0].weight,
    )


@pytest.mark.unit
def test_sce_inference():
    model = make_model()
    model.eval()

    images = torch.randn(2, 3, 32, 32)

    with torch.no_grad():
        output = model(images)

    assert output.loss.item() == 0.0
    assert output.projection is None
    assert output.embedding.shape == (2, 64)
    assert output.embedding.requires_grad is False
    assert model.queue.get().shape == (0, 32)


@pytest.mark.unit
def test_sce_multiview_input():
    model = make_model()

    batch = {
        "views": [
            {"image": torch.randn(2, 3, 32, 32)},
            {"image": torch.randn(2, 3, 32, 32)},
        ]
    }

    output = model(batch, stage="fit")

    assert output["queries"].shape == (2, 32)
    assert output["keys"].shape == (2, 32)
    assert torch.isfinite(output["loss"])
    assert model.queue.get().shape == (2, 32)


@pytest.mark.unit
def test_sce_single_view_validation():
    model = make_model()

    train_batch = {
        "view1": torch.randn(2, 3, 32, 32),
        "view2": torch.randn(2, 3, 32, 32),
    }

    model(train_batch, stage="fit")
    queue_before = model.queue.get().clone()

    model.eval()

    val_batch = {
        "image": torch.randn(2, 3, 32, 32),
        "label": torch.tensor([0, 1]),
    }

    output = model(val_batch, stage="validate")

    assert output["embedding"].shape == (2, 64)
    assert torch.equal(output["label"], val_batch["label"])
    assert "loss" not in output
    assert torch.equal(model.queue.get(), queue_before)


def test_sce_manager_checkpoint_resume(tmp_path):
    """Verify SCE training and full checkpoint resume through Manager."""
    torch.manual_seed(42)

    def make_data():
        return spt.data.DataModule(
            train=DataLoader(
                TinyDataset(),
                batch_size=2,
                num_workers=0,
            )
        )

    def make_trainer(max_steps, callbacks=None):
        return pl.Trainer(
            accelerator="cpu",
            devices=1,
            max_steps=max_steps,
            callbacks=callbacks or [],
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
        )

    optim = {"optimizer": {"type": "AdamW", "lr": 1e-3}}

    # First run: train for two optimization steps.
    model1 = make_model(optim=optim)
    trainer1 = make_trainer(max_steps=2)

    manager1 = spt.Manager(
        trainer=trainer1,
        module=model1,
        data=make_data(),
        seed=42,
    )
    manager1()

    assert trainer1.global_step == 2
    assert model1.queue.get().shape == (4, 32)

    # Save the actual Lightning training checkpoint.
    checkpoint_path = tmp_path / "sce_resume.ckpt"
    trainer1.save_checkpoint(str(checkpoint_path))
    assert checkpoint_path.is_file()

    # Confirm the checkpoint contains optimizer state.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    assert checkpoint["global_step"] == 2
    assert len(checkpoint["optimizer_states"]) > 0

    # Capture the queue and EMA teacher state before resuming.
    expected_state = {
        name: value.detach().cpu().clone()
        for name, value in model1.state_dict().items()
        if name.startswith(
            (
                "queue.",
                "backbone.teacher.",
                "projector.teacher.",
            )
        )
    }
    assert expected_state

    class VerifyRestoredState(pl.Callback):
        def __init__(self):
            self.checked = False

        def on_train_start(self, trainer, pl_module):
            # Check immediately after restoration,
            # before any additional training batches.
            assert trainer.global_step == 2

            restored_state = pl_module.state_dict()
            for name, expected in expected_state.items():
                torch.testing.assert_close(
                    restored_state[name].cpu(),
                    expected,
                )

            self.checked = True

    # Second run: restore and continue to step four.
    verifier = VerifyRestoredState()
    model2 = make_model(optim=optim)
    trainer2 = make_trainer(max_steps=4, callbacks=[verifier])

    manager2 = spt.Manager(
        trainer=trainer2,
        module=model2,
        data=make_data(),
        seed=42,
        ckpt_path=str(checkpoint_path.resolve()),
        weights_only=False,
    )
    manager2()

    assert verifier.checked
    assert trainer2.global_step == 4
    assert model2.queue.get().shape == (8, 32)


class TinyLabeledDataset(Dataset):
    """Two views plus a label, for the OnlineProbe test."""

    def __len__(self):
        return 8

    def __getitem__(self, index):
        return {
            "view1": torch.randn(3, 32, 32),
            "view2": torch.randn(3, 32, 32),
            "label": torch.tensor(index % 2),
        }


def test_sce_online_probe_fit():
    """OnlineProbe calls the wrapped forward as ``fn(batch, stage)`` positionally."""
    torch.manual_seed(0)
    model = make_model(optim={"optimizer": {"type": "AdamW", "lr": 1e-3}})
    probe = spt.OnlineProbe(
        model,
        name="linear_probe",
        input="embedding",
        target="label",
        probe=nn.Linear(64, 2),
        loss=nn.CrossEntropyLoss(),
        optimizer={"type": "Adam", "lr": 1e-2},
        metrics={"accuracy": MulticlassAccuracy(2)},
        verbose=False,
    )
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_steps=2,
        callbacks=[TeacherStudentCallback(), probe],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )
    data = spt.data.DataModule(
        train=DataLoader(TinyLabeledDataset(), batch_size=2, num_workers=0)
    )
    spt.Manager(trainer=trainer, module=model, data=data, seed=0)()
    assert trainer.global_step == 2
    assert model.queue.get().shape == (4, 32)
