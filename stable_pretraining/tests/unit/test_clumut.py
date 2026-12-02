"""Focused tests for CluMuT assignments, losses, and training integration."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import lightning as pl
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.utils.data import DataLoader, Dataset

import stable_pretraining as spt
from stable_pretraining.losses import CluMuTLoss
from stable_pretraining.methods import CluMuT

pytestmark = pytest.mark.unit

_example_path = (
    Path(__file__).resolve().parents[3]
    / "benchmarks"
    / "cifar10"
    / "clumut_cifar10.py"
)
_example_spec = importlib.util.spec_from_file_location(
    "clumut_cifar10_example", _example_path
)
_example = importlib.util.module_from_spec(_example_spec)
_example_spec.loader.exec_module(_example)
CluMuTDiagnosticsCallback = _example.CluMuTDiagnosticsCallback


def _model() -> CluMuT:
    backbone = nn.Sequential(
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(3, 8),
    )
    return CluMuT(
        encoder_name=backbone,
        projector_dims=(8, 4),
        n_prototypes=5,
        temperature=0.2,
    )


def test_assignments_and_loss_gradients_reach_encoder_and_prototypes():
    torch.manual_seed(0)
    model = _model()
    view_a = torch.randn(4, 3, 16, 16)
    view_b = torch.randn(4, 3, 16, 16)

    output = model(view_a, view_b)

    assert output.h_a.shape == (4, 5)
    assert output.h_b.shape == (4, 5)
    assert output.q_a.shape == (4, 5)
    assert output.q_b.shape == (4, 5)
    assert torch.allclose(output.q_a.sum(dim=-1), torch.ones(4))
    assert torch.isfinite(output.loss)
    assert torch.allclose(
        output.loss,
        output.mutual_targeting_loss + output.identitization_loss,
    )
    output.loss.backward()

    assert model.prototypes.grad is not None
    assert model.prototypes.grad.abs().sum() > 0
    backbone_weight = model.backbone[-1].weight
    assert backbone_weight.grad is not None
    assert backbone_weight.grad.abs().sum() > 0


def test_identical_views_have_zero_mutual_targeting_loss():
    model = _model().eval()
    images = torch.randn(4, 3, 16, 16)

    with torch.no_grad():
        output = model(images, images)

    assert output.mutual_targeting_loss.item() == pytest.approx(0.0, abs=1e-6)
    assert torch.allclose(output.q_a, output.q_b)


def test_different_views_produce_nonzero_mutual_targeting_loss():
    torch.manual_seed(2)
    model = _model().eval()
    view_a = torch.randn(4, 3, 16, 16)
    view_b = torch.randn(4, 3, 16, 16) + 2

    output = model(view_a, view_b)

    assert output.mutual_targeting_loss.item() > 0
    assert not torch.allclose(output.q_a, output.q_b)


def test_mutual_targeting_loss_sums_per_instance_kl_terms():
    loss = CluMuTLoss()
    q_a = torch.softmax(torch.randn(4, 5), dim=-1)
    q_b = torch.softmax(torch.randn(4, 5), dim=-1)
    log_q_a = q_a.log()
    log_q_b = q_b.log()
    expected = 0.5 * (
        torch.nn.functional.kl_div(log_q_a, q_b.detach(), reduction="sum")
        + torch.nn.functional.kl_div(log_q_b, q_a.detach(), reduction="sum")
    )
    actual = loss.mutual_targeting_loss(q_a, q_b)
    batchmean = 0.5 * (
        torch.nn.functional.kl_div(log_q_a, q_b.detach(), reduction="batchmean")
        + torch.nn.functional.kl_div(log_q_b, q_a.detach(), reduction="batchmean")
    )

    assert torch.allclose(actual, expected)
    assert torch.allclose(actual, batchmean * q_a.shape[0])


def test_identitization_is_finite_for_constant_dimensions_and_rejects_batch_one():
    loss = CluMuTLoss()
    h_a = torch.ones(3, 4, requires_grad=True)
    h_b = torch.ones(3, 4, requires_grad=True)
    result = loss.identitization_loss(h_a, h_b)
    assert torch.isfinite(result)
    result.backward()
    assert torch.isfinite(h_a.grad).all()
    assert torch.isfinite(h_b.grad).all()

    with pytest.raises(ValueError, match="batch size of at least 2"):
        loss.identitization_loss(torch.ones(1, 4), torch.ones(1, 4))


def test_correlation_and_identitization_match_hand_computed_reference():
    loss = CluMuTLoss(lambd=0.5)
    h_a = torch.tensor([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
    h_b = torch.tensor([[-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0], [1.0, 1.0]])

    correlation = loss.correlation(h_a, h_b)
    torch.testing.assert_close(correlation, torch.tensor([[1.0, 0.0], [0.0, 0.0]]))
    torch.testing.assert_close(loss.identitization_loss(h_a, h_b), torch.tensor(1.0))


def test_saturated_assignments_keep_losses_and_gradients_finite():
    loss = CluMuTLoss()
    q_a = torch.tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)
    q_b = torch.tensor([[0.0, 1.0], [1.0, 0.0]], requires_grad=True)
    h_a = torch.tensor([[-1000.0, 1000.0], [1000.0, -1000.0], [-500.0, 500.0]])
    h_b = -h_a
    h_a.requires_grad_()
    h_b.requires_grad_()

    mutual = loss.mutual_targeting_loss(q_a, q_b)
    identitization = loss.identitization_loss(h_a, h_b)
    total = mutual + identitization
    assert torch.isfinite(total)
    total.backward()
    for gradient in (q_a.grad, q_b.grad, h_a.grad, h_b.grad):
        assert gradient is not None and torch.isfinite(gradient).all()


def test_framework_batch_dict_contract_returns_training_state():
    model = _model()
    batch = {"views": [torch.randn(4, 3, 16, 16), torch.randn(4, 3, 16, 16)]}

    state = model(batch, stage="validate")

    assert isinstance(state, dict)
    assert torch.isfinite(state["loss"])
    assert state["embedding"].shape == (8, 8)


def test_framework_batch_contract_supports_single_view_and_probe_labels():
    model = _model().eval()
    labels = torch.tensor([2, 3, 4, 5])
    single = model({"image": torch.randn(4, 3, 16, 16), "label": labels}, stage="val")
    assert single["embedding"].shape == (4, 8)
    assert torch.equal(single["label"], labels)
    assert "loss" not in single

    paired = model(
        {
            "views": [torch.randn(4, 3, 16, 16), torch.randn(4, 3, 16, 16)],
            "label": labels,
        },
        stage="val",
    )
    assert paired["embedding"].shape == (8, 8)
    assert torch.equal(paired["label"], torch.cat((labels, labels)))


class _DistributedCorrelation(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.loss = CluMuTLoss()

    def forward(self, h_a, h_b):
        h_a = h_a * self.scale
        h_b = h_b * self.scale
        correlation = self.loss.correlation(h_a, h_b)
        return self.loss.identitization_loss(h_a, h_b, correlation), correlation


def _ddp_clumut_correlation(rank, rendezvous):
    from datetime import timedelta

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=45),
    )
    try:
        model = torch.nn.parallel.DistributedDataParallel(_DistributedCorrelation())
        h_a = torch.tensor(
            [[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]]
        )
        if rank == 0:
            h_b = h_a.clone()
            expected = torch.eye(2)
        else:
            h_b = h_a[:, [1, 0]]
            expected = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
        loss, correlation = model(h_a, h_b)
        torch.testing.assert_close(correlation, expected)
        loss.backward()
        assert model.module.scale.grad is not None
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo unavailable")
def test_two_process_ddp_correlation_uses_each_gpu_local_batch(tmp_path):
    mp.spawn(
        _ddp_clumut_correlation,
        args=((tmp_path / "clumut-ddp-rendezvous").as_uri(),),
        nprocs=2,
        join=True,
    )


def test_diagnostics_report_losses_shapes_assignments_correlation_and_gradients(capsys):
    model = _model()
    callback = CluMuTDiagnosticsCallback(log_every=100, initial_batches=3)
    trainer = SimpleNamespace(current_epoch=0, global_step=1)
    callback.on_fit_start(trainer, model)
    callback.on_train_batch_start(trainer, model, {}, batch_idx=0)
    output = model(torch.randn(4, 3, 16, 16), torch.randn(4, 3, 16, 16))
    output.loss.backward()
    callback.on_train_batch_end(
        trainer,
        model,
        {
            "loss": output.loss,
            "mutual_targeting_loss": output.mutual_targeting_loss,
            "identitization_loss": output.identitization_loss,
            "h_a": output.h_a,
            "h_b": output.h_b,
            "q_a": output.q_a,
            "q_b": output.q_b,
            "correlation": output.correlation,
        },
        {},
        batch_idx=0,
    )
    callback.on_fit_end(trainer, model)
    logged = capsys.readouterr().out

    assert "epoch=1 step=1" in logged
    assert "mutual=" in logged and "identitization=" in logged and "total=" in logged
    assert "h_a=(4, 5)" in logged and "q_b=(4, 5)" in logged
    assert "h_a_std=" in logged and "h_a_mean_prototype_std=" in logged
    assert "corr_diag_mean=" in logged and "corr_diag_minmax=" in logged
    assert "corr_offdiag_abs=" in logged
    assert "corr_offdiag_minmax=" in logged
    assert "grad_norms={" in logged
    assert "'projector':" in logged and "'prototypes':" in logged


def test_diagnostics_warn_on_collapsed_assignments(capsys):
    callback = CluMuTDiagnosticsCallback()
    trainer = SimpleNamespace(current_epoch=2, global_step=101)
    assignments = torch.tensor([[0.9998, 0.0001, 0.0001]]).repeat(4, 1)
    output = {
        "loss": torch.tensor(1.0),
        "mutual_targeting_loss": torch.tensor(0.2),
        "identitization_loss": torch.tensor(0.8),
        "h_a": torch.randn(4, 3),
        "h_b": torch.randn(4, 3),
        "q_a": assignments,
        "q_b": assignments,
        "correlation": torch.eye(3),
    }

    callback.on_train_batch_end(trainer, None, output, {}, batch_idx=0)

    logged = capsys.readouterr().out
    assert "WARNING epoch=3 step=101: assignment entropy is very low" in logged
    assert "most samples assign >=99%" in logged


def test_diagnostics_warn_on_non_finite_losses_assignments_and_correlation(capsys):
    callback = CluMuTDiagnosticsCallback()
    trainer = SimpleNamespace(current_epoch=0, global_step=1)
    assignments = torch.tensor([[float("nan"), 0.5, 0.5]]).repeat(2, 1)
    output = {
        "loss": torch.tensor(float("nan")),
        "mutual_targeting_loss": torch.tensor(0.2),
        "identitization_loss": torch.tensor(0.8),
        "h_a": torch.randn(2, 3),
        "h_b": torch.randn(2, 3),
        "q_a": assignments,
        "q_b": assignments,
        "correlation": torch.full((3, 3), float("nan")),
    }

    callback.on_train_batch_end(trainer, None, output, {}, batch_idx=0)

    logged = capsys.readouterr().out
    assert "WARNING epoch=1 step=1: non-finite CluMuT loss" in logged
    assert "WARNING epoch=1 step=1: non-finite assignments" in logged
    assert "WARNING epoch=1 step=1: non-finite correlation matrix" in logged


class _TwoViewDataset(Dataset):
    def __init__(self):
        generator = torch.Generator().manual_seed(4)
        self.views_a = torch.randn(4, 3, 16, 16, generator=generator)
        self.views_b = torch.randn(4, 3, 16, 16, generator=generator)

    def __len__(self):
        return len(self.views_a)

    def __getitem__(self, index):
        return {"views": (self.views_a[index], self.views_b[index])}


def test_lightning_training_step_runs_with_two_view_loader():
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_steps=1,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        limit_val_batches=0,
    )
    model = CluMuT(
        encoder_name=nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 8)
        ),
        projector_dims=(8, 4),
        n_prototypes=5,
    )
    trainer.fit(
        model,
        train_dataloaders=DataLoader(_TwoViewDataset(), batch_size=4),
    )


def test_manager_trains_clumut_and_resumes_from_checkpoint(tmp_path, monkeypatch):
    config = spt.get_config()
    monkeypatch.setattr(config, "_cache_dir", str(tmp_path / "runs"))
    monkeypatch.setattr(config, "_cleanup", {**config.cleanup, "checkpoints": False})

    def make_model():
        return _model()

    def make_manager(max_steps, ckpt_path=None):
        trainer = pl.Trainer(
            accelerator="cpu",
            devices=1,
            max_steps=max_steps,
            logger=False,
            enable_checkpointing=True,
            enable_model_summary=False,
            enable_progress_bar=False,
            limit_val_batches=0,
        )
        return spt.Manager(
            trainer=trainer,
            module=make_model(),
            data=spt.data.DataModule(
                train=DataLoader(_TwoViewDataset(), batch_size=4)
            ),
            seed=7,
            ckpt_path=ckpt_path,
            weights_only=False,
        )

    first = make_manager(max_steps=1)
    first()
    checkpoint = first._run_dir / "checkpoints" / "last.ckpt"
    assert checkpoint.is_file()

    resumed = make_manager(max_steps=2, ckpt_path=str(checkpoint))
    resumed()
    assert resumed.trainer.global_step == 2
