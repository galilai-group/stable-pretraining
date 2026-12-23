"""Integration tests for LeWM training and checkpoint resumption."""

import lightning as pl
import torch
import pytest
import stable_pretraining as spt
from torch.utils.data import DataLoader, Dataset
from transformers import ViTConfig, ViTModel

from stable_pretraining.methods.lewm import LeWM

pytestmark = pytest.mark.unit


class SyntheticSequences(Dataset):
    """Synthetic sequences for training tests."""

    def __len__(self):
        return 8

    def __getitem__(self, index):
        generator = torch.Generator().manual_seed(index)
        return {
            "pixels": torch.randn(4, 3, 32, 32, generator=generator),
            "action": torch.randn(4, 3, generator=generator),
        }


def make_method():
    encoder = ViTModel(
        ViTConfig(
            image_size=32,
            patch_size=8,
            num_channels=3,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            intermediate_size=64,
        )
    )

    method = LeWM(
        encoder_name=encoder,
        action_dim=3,
        projector_dims=(32, 16),
        history_size=3,
        num_preds=1,
        predictor_depth=1,
        predictor_heads=2,
        predictor_dim_head=8,
        predictor_mlp_dim=64,
    )
    method.optim = {"optimizer": {"type": "AdamW", "lr": 1e-3}}
    return method


class LabeledSequences(SyntheticSequences):
    """Synthetic sequences with a class label for an online probe."""

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        sample["label"] = torch.tensor(index % 2)
        return sample


def test_lewm_online_probe_fit(tmp_path):
    """LeWM trains with an OnlineProbe, which calls forward(batch, stage)."""
    import torchmetrics

    pl.seed_everything(0)
    method = make_method()
    probe = spt.callbacks.OnlineProbe(
        method,
        name="probe",
        input="embedding",
        target="label",
        probe=torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(4 * 16, 2)),
        loss=torch.nn.CrossEntropyLoss(),
        metrics={"top1": torchmetrics.classification.MulticlassAccuracy(num_classes=2)},
    )
    loader = DataLoader(LabeledSequences(), batch_size=2)
    trainer = pl.Trainer(
        max_steps=2,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        limit_val_batches=1,
        callbacks=[probe],
        default_root_dir=tmp_path,
    )
    spt.Manager(
        trainer=trainer,
        module=method,
        data=spt.data.DataModule(train=loader, val=loader),
        seed=0,
    )()
    assert trainer.global_step == 2
    assert "train/probe_loss" in trainer.callback_metrics


def test_lewm_training_and_resume(tmp_path):
    """Train real LeWM components, save a checkpoint, and resume."""
    pl.seed_everything(42)

    loader = DataLoader(SyntheticSequences(), batch_size=2)
    data = spt.data.DataModule(train=loader)

    method = make_method()
    trainer = pl.Trainer(
        max_steps=2,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=True,
        default_root_dir=tmp_path,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )

    manager = spt.Manager(
        trainer=trainer,
        module=method,
        data=data,
        seed=42,
    )
    manager()

    assert trainer.global_step == 2

    checkpoint = tmp_path / "lewm.ckpt"
    trainer.save_checkpoint(checkpoint)
    assert checkpoint.exists()

    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert "state_dict" in saved
    assert saved["optimizer_states"]

    resumed_method = make_method()
    resumed_trainer = pl.Trainer(
        max_steps=3,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )

    resumed_manager = spt.Manager(
        trainer=resumed_trainer,
        module=resumed_method,
        data=data,
        seed=42,
        ckpt_path=str(checkpoint.resolve()),
        weights_only=False,
    )
    resumed_manager()

    assert resumed_trainer.global_step == 3
