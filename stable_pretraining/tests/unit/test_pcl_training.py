"""Small CPU training integration test for PCL."""

import subprocess
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import lightning as pl
import pytest
import torch
import torch.distributed as dist
import stable_pretraining as spt
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.strategies import DDPStrategy
from torch import nn
from torch.utils.data import DataLoader, Dataset

from stable_pretraining.callbacks import TeacherStudentCallback
from stable_pretraining.data import DataModule
from stable_pretraining.methods.pcl import (
    PCL,
    PCLClusteringCallback,
    extract_clustering_features,
)
from stable_pretraining.tests.distributed._dist_harness import _free_port


class TinyEncoder(nn.Module):
    """Small image encoder used for PCL integration tests."""

    def __init__(self):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.linear = nn.Linear(3, 16)

    def forward(self, x):
        return self.linear(self.pool(x).flatten(1))


class TinyDataset(Dataset):
    """Synthetic dataset providing two augmented views and sample indices."""

    def __len__(self):
        return 16

    def __getitem__(self, index):
        generator = torch.Generator().manual_seed(index)

        image = torch.randn(3, 8, 8, generator=generator, dtype=torch.float32)

        return {
            "image": image,
            "view1": image,
            "view2": image + 0.05,
            "indices": torch.tensor(index, dtype=torch.long),
        }


@pytest.mark.unit
def test_pcl_lightning_training_updates_ema(tmp_path):
    torch.manual_seed(7)

    model = PCL(
        encoder_name=TinyEncoder(),
        projector_dims=(32, 8),
        queue_length=16,
        temperature=0.2,
    )

    model.optim = {
        "optimizer": {
            "type": "SGD",
            "lr": 0.1,
        },
    }

    student_before = [p.detach().clone() for p in model.backbone.student.parameters()]
    teacher_before = [p.detach().clone() for p in model.backbone.teacher.parameters()]

    trainer = pl.Trainer(
        max_epochs=1,
        limit_train_batches=4,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[TeacherStudentCallback(verbose=False)],
        default_root_dir=tmp_path,
    )

    trainer.fit(
        model,
        train_dataloaders=DataLoader(
            TinyDataset(),
            batch_size=4,
            shuffle=False,
            num_workers=0,
        ),
    )

    assert trainer.global_step == 4

    assert any(
        not torch.equal(before, after)
        for before, after in zip(
            student_before,
            model.backbone.student.parameters(),
        )
    )

    assert any(
        not torch.equal(before, after)
        for before, after in zip(
            teacher_before,
            model.backbone.teacher.parameters(),
        )
    )

    assert model.queue.get().shape[0] == 16


@pytest.mark.unit
def test_extract_clustering_features_preserves_indices():
    torch.manual_seed(7)

    model = PCL(
        encoder_name=TinyEncoder(),
        projector_dims=(32, 8),
        queue_length=16,
    )
    model.train()

    dataloader = DataLoader(
        TinyDataset(),
        batch_size=4,
        shuffle=True,
        num_workers=0,
    )

    queue_before = model.queue.get().clone()

    features = extract_clustering_features(model, dataloader)

    assert features.shape == (16, 8)
    assert torch.isfinite(features).all()

    torch.testing.assert_close(
        features.norm(dim=1),
        torch.ones(16),
    )

    # Extractor must restore training state.
    assert model.training

    # Extractor must not modify the negative queue.
    torch.testing.assert_close(
        model.queue.get(),
        queue_before,
    )

    # Verify index ordering against individual teacher outputs.
    model.eval()
    dataset = TinyDataset()

    with torch.no_grad():
        for idx in (0, 3, 9, 15):
            image = dataset[idx]["image"].unsqueeze(0)

            expected = model.projector.forward_teacher(
                model.backbone.forward_teacher(image)
            )
            expected = torch.nn.functional.normalize(expected, dim=-1)

            torch.testing.assert_close(
                features[idx],
                expected.squeeze(0),
            )


@pytest.mark.unit
def test_pcl_clustering_callback_respects_warmup():
    torch.manual_seed(7)

    model = PCL(
        encoder_name=TinyEncoder(),
        projector_dims=(32, 8),
        queue_length=16,
    )

    loader = DataLoader(
        TinyDataset(),
        batch_size=4,
        shuffle=False,
    )

    callback = PCLClusteringCallback(
        dataloader=loader,
        num_clusters=3,
        warmup_epochs=1,
    )

    trainer = SimpleNamespace(
        current_epoch=0,
        world_size=1,
    )

    # Epoch 0: warm-up, no clustering.
    callback.on_train_epoch_start(trainer, model)

    assert model.cluster_assignments.numel() == 0

    # Epoch 1: clustering begins.
    trainer.current_epoch = 1
    callback.on_train_epoch_start(trainer, model)

    assert model.cluster_assignments.shape == (16,)
    assert model.cluster_prototypes.shape == (3, 8)
    assert model.cluster_concentrations.shape == (3,)

    assert torch.isfinite(model.cluster_concentrations).all()
    assert (model.cluster_concentrations > 0).all()


class PCLLossRecorder(Callback):
    """Record PCL losses during Lightning training."""

    def __init__(self):
        super().__init__()
        self.records = []

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.records.append(
            {
                "epoch": trainer.current_epoch,
                "instance_loss": outputs["instance_loss"].detach().cpu().item(),
                "prototype_loss": (
                    None
                    if outputs.get("prototype_loss") is None
                    else outputs["prototype_loss"].detach().cpu().item()
                ),
                "total_loss": outputs["loss"].detach().cpu().item(),
            }
        )


@pytest.mark.unit
@pytest.mark.parametrize("precision", ["32-true", "bf16-true", "64-true"])
def test_pcl_warmup_to_prototype_training(tmp_path, precision):
    """Run warm-up followed by prototype training with clustering refresh."""
    torch.manual_seed(7)

    model = PCL(
        encoder_name=TinyEncoder(),
        projector_dims=(32, 8),
        queue_length=16,
        temperature=0.2,
        num_proto_negatives=1,
    )
    model.optim = {"optimizer": {"type": "SGD", "lr": 0.1}}

    dataset = TinyDataset()

    train_loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0,
    )

    clustering_loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0,
    )

    clustering_callback = PCLClusteringCallback(
        dataloader=clustering_loader,
        num_clusters=(8, 10),
        warmup_epochs=1,
        refresh_every=1,
        seed=7,
    )

    loss_recorder = PCLLossRecorder()

    trainer = pl.Trainer(
        max_epochs=2,
        accelerator="cpu",
        devices=1,
        precision=precision,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[
            TeacherStudentCallback(verbose=False),
            clustering_callback,
            loss_recorder,
        ],
        default_root_dir=tmp_path,
    )

    trainer.fit(model, train_dataloaders=train_loader)

    # Two epochs, eight batches per epoch.
    assert trainer.global_step == 16

    # Clustering must have started after warm-up.
    assert model.cluster_assignments.shape == (16,)
    assert model.cluster_prototypes.shape == (8, 8)
    assert model.cluster_concentrations.shape == (8,)

    # Prototype temperatures must remain positive.
    assert torch.isfinite(model.cluster_concentrations).all()
    assert (model.cluster_concentrations > 0).all()

    warmup_records = [r for r in loss_recorder.records if r["epoch"] == 0]
    prototype_records = [r for r in loss_recorder.records if r["epoch"] == 1]

    assert len(warmup_records) == 8
    assert len(prototype_records) == 8

    # Warm-up: instance-only training.
    for record in warmup_records:
        assert record["prototype_loss"] is None
        assert torch.isfinite(torch.tensor(record["instance_loss"]))
        assert record["total_loss"] == pytest.approx(record["instance_loss"])

    # After clustering: both objectives must contribute.
    for record in prototype_records:
        assert record["prototype_loss"] is not None
        assert torch.isfinite(torch.tensor(record["prototype_loss"]))
        assert record["total_loss"] == pytest.approx(
            record["instance_loss"] + record["prototype_loss"],
            rel=1e-5,
            abs=1e-6,
        )
    assert len(model.additional_clusterings) == 1

    second = model.additional_clusterings[0]

    assert second.assignments.shape == (16,)
    assert second.prototypes.shape == (10, 8)
    assert second.concentrations.shape == (10,)

    assert torch.isfinite(second.concentrations).all()
    assert (second.concentrations > 0).all()


@pytest.mark.unit
def test_pcl_multiresolution_clustering_callback():
    """Refresh multiple clustering resolutions after warm-up."""
    torch.manual_seed(7)

    model = PCL(
        encoder_name=TinyEncoder(),
        projector_dims=(32, 8),
        queue_length=16,
    )

    loader = DataLoader(
        TinyDataset(),
        batch_size=4,
        shuffle=False,
        num_workers=0,
    )

    callback = PCLClusteringCallback(
        dataloader=loader,
        num_clusters=(3, 5),
        warmup_epochs=1,
        seed=7,
    )

    trainer = SimpleNamespace(
        current_epoch=0,
        world_size=1,
    )

    # Warm-up: no clustering should exist.
    callback.on_train_epoch_start(trainer, model)
    assert model.cluster_assignments.numel() == 0

    # First clustering refresh.
    trainer.current_epoch = 1
    callback.on_train_epoch_start(trainer, model)

    assert model.cluster_prototypes.shape == (3, 8)
    assert len(model.additional_clusterings) == 1

    second = model.additional_clusterings[0]
    assert second.prototypes.shape == (5, 8)

    for concentrations in (
        model.cluster_concentrations,
        second.concentrations,
    ):
        assert torch.isfinite(concentrations).all()
        assert (concentrations > 0).all()
        torch.testing.assert_close(
            concentrations.mean(),
            torch.tensor(0.2),
        )


@pytest.mark.unit
def test_pcl_manager_checkpoint_resume(tmp_path):
    """Restore PCL training state before the first resumed optimizer step."""
    dataset = TinyDataset()
    train_loader = DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0)
    cluster_loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0)

    def make_pcl():
        model = PCL(
            encoder_name=TinyEncoder(),
            projector_dims=(32, 8),
            queue_length=13,
            temperature=0.2,
            num_proto_negatives=1,
        )
        model.optim = {"optimizer": {"type": "AdamW", "lr": 0.001}}
        return model

    def make_trainer(epochs, *extra_callbacks):
        return pl.Trainer(
            max_epochs=epochs,
            accelerator="cpu",
            devices=1,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            callbacks=[
                TeacherStudentCallback(verbose=False),
                PCLClusteringCallback(
                    dataloader=cluster_loader,
                    num_clusters=(8, 10),
                    warmup_epochs=1,
                    refresh_every=10,
                    seed=7,
                ),
                *extra_callbacks,
            ],
            default_root_dir=tmp_path,
        )

    model = make_pcl()
    trainer = make_trainer(2)
    spt.Manager(
        trainer=trainer, module=model, data=DataModule(train=train_loader), seed=7
    )()

    path = tmp_path / "pcl_resume.ckpt"
    trainer.save_checkpoint(path)
    saved = torch.load(path, weights_only=False)
    assert saved["global_step"] == 16
    assert saved["state_dict"]["queue.filled"]
    assert saved["optimizer_states"][0]["state"]

    class CheckRestoredState(Callback):
        def on_train_start(self, trainer, pl_module):
            assert trainer.global_step == saved["global_step"]
            prefixes = (
                "queue.",
                "backbone.teacher.",
                "projector.teacher.",
                "cluster_",
                "additional_clusterings.",
            )
            expected = {
                name: tensor
                for name, tensor in saved["state_dict"].items()
                if name.startswith(prefixes)
            }
            actual = {
                name: tensor
                for name, tensor in pl_module.state_dict().items()
                if name.startswith(prefixes)
            }
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(
                trainer.optimizers[0].state_dict(),
                saved["optimizer_states"][0],
            )

    recorder = PCLLossRecorder()
    resumed_trainer = make_trainer(3, CheckRestoredState(), recorder)
    spt.Manager(
        trainer=resumed_trainer,
        module=make_pcl(),
        data=DataModule(train=train_loader),
        seed=7,
        ckpt_path=str(path),
        weights_only=False,
    )()

    assert resumed_trainer.global_step == 24
    assert len(recorder.records) == 8
    assert all(record["prototype_loss"] is not None for record in recorder.records)


class CheckPCLAcrossRanks(Callback):
    """Assert synchronized PCL state and local prototype sampling in each worker."""

    def __init__(self, output_dir):
        super().__init__()
        self.output_dir = output_dir
        self.keys = []
        self.candidates = []
        self.saw_prototype_gradients = False

    def _record_candidates(self, module, args, kwargs):
        self.candidates.append(
            (kwargs["positive_prototypes"], kwargs["negative_prototypes"])
        )

    def on_train_start(self, trainer, pl_module):
        assert trainer.world_size == 2
        pl_module.prototype_loss_fn.register_forward_pre_hook(
            self._record_candidates, with_kwargs=True
        )

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self.candidates.clear()

    def on_train_epoch_start(self, trainer, pl_module):
        if trainer.current_epoch == 0:
            return
        assert pl_module.cluster_assignments.shape == (len(TinyDataset()),)
        assert len(pl_module.additional_clusterings) == 1
        for name, tensor in pl_module.state_dict().items():
            if name.startswith(("cluster_", "additional_clusterings.")):
                rank_zero = tensor.clone()
                dist.broadcast(rank_zero, src=0)
                torch.testing.assert_close(tensor, rank_zero)

    def on_after_backward(self, trainer, pl_module):
        grads = [p.grad for p in pl_module.parameters() if p.requires_grad]
        assert grads and all(
            grad is not None and torch.isfinite(grad).all() for grad in grads
        )
        if trainer.current_epoch == 1:
            self.saw_prototype_gradients |= any(
                torch.count_nonzero(grad) > 0 for grad in grads
            )

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        rank_keys = [torch.empty_like(outputs["keys"]) for _ in range(2)]
        dist.all_gather(rank_keys, outputs["keys"])
        self.keys.extend(rank_keys)
        torch.testing.assert_close(pl_module.queue.get(), torch.cat(self.keys))
        assert torch.isfinite(outputs["loss"])
        assert torch.isfinite(outputs["instance_loss"])

        if trainer.current_epoch == 0:
            assert not self.candidates
            assert "prototype_loss" not in outputs
            assert not pl_module.cluster_assignments.numel()
            return

        assert torch.isfinite(outputs["prototype_loss"])
        levels = [
            (pl_module.cluster_assignments, pl_module.cluster_prototypes),
            *[
                (state.assignments, state.prototypes)
                for state in pl_module.additional_clusterings
            ],
        ]
        assert len(self.candidates) == len(levels) == 2
        for (assignments, prototypes), (positive, negative) in zip(
            levels, self.candidates
        ):
            torch.testing.assert_close(
                positive, prototypes[assignments[batch["indices"]]]
            )
            assert negative.shape == (
                pl_module.num_proto_negatives,
                prototypes.shape[1],
            )
            assert not (negative[:, None] == positive[None, :]).all(dim=-1).any()

    def on_train_end(self, trainer, pl_module):
        assert self.saw_prototype_gradients
        (self.output_dir / f"rank-{trainer.global_rank}").touch()


def _train_pcl_ddp(output_dir):
    class RankZeroClusteringDataset(TinyDataset):
        def __getitem__(self, index):
            assert dist.get_rank() == 0
            return super().__getitem__(index)

    torch.manual_seed(7)
    model = PCL(
        encoder_name=TinyEncoder(),
        projector_dims=(32, 8),
        queue_length=40,
        num_proto_negatives=1,
    )
    model.optim = {"optimizer": {"type": "SGD", "lr": 0.01}}
    train_loader = DataLoader(TinyDataset(), batch_size=2)
    cluster_loader = DataLoader(RankZeroClusteringDataset(), batch_size=4)
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=2,
        strategy=DDPStrategy(
            process_group_backend="gloo",
            timeout=timedelta(seconds=45),
        ),
        max_epochs=2,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=output_dir,
        callbacks=[
            PCLClusteringCallback(
                cluster_loader, num_clusters=(8, 10), warmup_epochs=1
            ),
            CheckPCLAcrossRanks(output_dir),
            TeacherStudentCallback(verbose=False),
        ],
    )

    trainer.fit(model, train_dataloaders=train_loader)


@pytest.mark.unit
@pytest.mark.distributed
@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable"
)
def test_pcl_trains_through_clustering_refresh_with_two_ddp_ranks(tmp_path):
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nproc-per-node=2",
            "--master-addr=127.0.0.1",
            f"--master-port={_free_port()}",
            "-m",
            "stable_pretraining.tests.unit.test_pcl_training",
            str(tmp_path),
        ],
        check=True,
        timeout=120,
    )
    assert sorted(file.name for file in tmp_path.glob("rank-*")) == ["rank-0", "rank-1"]


if __name__ == "__main__":
    _train_pcl_ddp(Path(sys.argv[1]))
