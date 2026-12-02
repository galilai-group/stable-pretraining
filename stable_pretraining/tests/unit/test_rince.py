"""Unit tests for RINCE functionality."""

from copy import deepcopy

import lightning as pl
import pytest
import torch
import torch.nn as nn
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import DataLoader

import stable_pretraining as spt
from stable_pretraining.losses import RINCELoss
from stable_pretraining.methods import RINCE


@pytest.fixture
def encoder():
    return nn.Sequential(
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(3, 16),
    )


@pytest.mark.unit
class TestRINCEUnit:
    """Unit tests for RINCE components without actual training."""

    def test_rince_exported(self):
        from stable_pretraining import RINCE as PublicRINCE

        assert spt.RINCE is PublicRINCE is RINCE
        assert "RINCE" in spt.__all__
        assert "RINCE" in dir(spt)

    def test_rince_initialization(self, encoder):
        """Test RINCE initialization and loss configuration."""
        model = RINCE(
            encoder_name=encoder,
            projector_dims=(32, 16),
            q=0.5,
            lam=0.5,
        )

        assert model.backbone is encoder
        assert isinstance(model.simclr_loss, RINCELoss)
        assert model.simclr_loss.q == 0.5
        assert model.simclr_loss.lam == 0.5

    def test_rince_forward(self, encoder):
        """Test forward pass with two augmented views."""
        model = RINCE(encoder_name=encoder, projector_dims=(32, 16))

        v1 = torch.randn(4, 3, 32, 32)
        v2 = torch.randn(4, 3, 32, 32)

        output = model(v1, v2)

        assert output.loss.ndim == 0
        assert torch.isfinite(output.loss)
        assert output.embedding.shape == (8, 16)
        assert output.projection.shape == (8, 16)

    def test_rince_gradients(self, encoder):
        """Test gradient propagation through the complete method."""
        model = RINCE(encoder_name=encoder, projector_dims=(32, 16))

        v1 = torch.randn(4, 3, 32, 32)
        v2 = torch.randn(4, 3, 32, 32)

        output = model(v1, v2)
        output.loss.backward()

        assert encoder[2].weight.grad is not None
        assert torch.isfinite(encoder[2].weight.grad).all()

    def test_rince_eval_mode(self, encoder):
        """Test single-view inference without contrastive loss."""
        model = RINCE(encoder_name=encoder, projector_dims=(32, 16))
        model.eval()

        image = torch.randn(4, 3, 32, 32)
        output = model(image)

        assert output.loss.item() == 0.0
        assert output.embedding.shape == (4, 16)
        assert output.projection is None

    @pytest.mark.parametrize("q", [-0.1, 0.0, 1.5])
    def test_invalid_q(self, encoder, q):
        """Test rejection of invalid q values."""
        with pytest.raises(ValueError):
            RINCE(encoder_name=encoder, projector_dims=(32, 16), q=q)


class _TrainingTrace(pl.Callback):
    def __init__(self):
        self.losses = []

    def on_train_start(self, trainer, pl_module):
        self.step = trainer.global_step
        self.weights = deepcopy(pl_module.state_dict())
        self.optimizer = deepcopy(trainer.optimizers[0].state_dict())

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.losses.append(outputs["loss"].detach().cpu())


@pytest.mark.unit
def test_rince_manager_training_and_resume(tmp_path):
    generator = torch.Generator().manual_seed(42)
    images = torch.randn(8, 3, 4, 4, generator=generator)
    noise = 0.1 * torch.randn(images.shape, generator=generator)
    samples = [
        {"views": [{"image": a}, {"image": b}]} for a, b in zip(images, images + noise)
    ]

    def run(epochs, name, ckpt_path=None):
        trace = _TrainingTrace()
        checkpoint = ModelCheckpoint(
            dirpath=tmp_path / name, save_last=True, save_top_k=0
        )
        trainer = pl.Trainer(
            accelerator="cpu",
            devices=1,
            max_epochs=epochs,
            default_root_dir=tmp_path,
            callbacks=[trace, checkpoint],
            logger=CSVLogger(tmp_path, name=name),
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        module = spt.Module(
            forward=spt.forward.simclr,
            backbone=nn.Sequential(nn.Flatten(), nn.Linear(48, 8)),
            projector=nn.Linear(8, 4),
            simclr_loss=RINCELoss(temperature=0.5, q=0.1, lam=0.01),
            optim={"optimizer": {"type": "AdamW", "lr": 0.01}},
        )
        manager = spt.Manager(
            trainer=trainer,
            module=module,
            data=spt.data.DataModule(train=DataLoader(samples, batch_size=4)),
            ckpt_path=ckpt_path,
            weights_only=False,
        )
        manager()
        assert len(trace.losses) == 2
        assert torch.isfinite(torch.stack(trace.losses)).all()
        assert any(
            not torch.equal(value, trace.weights[name])
            for name, value in module.named_parameters()
        )
        return trainer, trace, checkpoint.last_model_path

    trainer, first, checkpoint = run(1, "initial")
    assert first.step == 0 and trainer.global_step == 2
    assert checkpoint
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert saved["global_step"] == 2
    assert saved["optimizer_states"][0]["state"]

    trainer, resumed, _ = run(2, "resumed", ckpt_path=checkpoint)
    assert resumed.step == saved["global_step"]
    torch.testing.assert_close(resumed.weights, saved["state_dict"])
    torch.testing.assert_close(resumed.optimizer, saved["optimizer_states"][0])
    assert trainer.global_step == 4
