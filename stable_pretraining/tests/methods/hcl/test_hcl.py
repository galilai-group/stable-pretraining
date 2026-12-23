"""Unit tests for HCL (Contrastive Learning with Hard Negative Samples)."""

import os

import lightning as pl
import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torchmetrics
from torch.utils.data import DataLoader, Dataset

import stable_pretraining as spt
from stable_pretraining import forward
from stable_pretraining._config import get_config
from stable_pretraining.losses import HCLLoss, NTXEntLoss
from stable_pretraining.methods import HCL

pytestmark = pytest.mark.unit


def official_hcl_criterion(out_1, out_2, tau_plus, batch_size, beta, temperature):
    """Reference loss from the official HCL implementation.

    Adapted from ``criterion(..., estimator="hard")`` in ``image/main.py`` of
    https://github.com/joshr17/HCL (MIT License, Copyright (c) 2020 Josh
    Robinson). Changes: inputs are normalised here (the official ``Model``
    returns normalised projections), ``temperature`` is an argument instead of
    a global, and the negative mask is built inline on the inputs' device.
    """
    out_1 = F.normalize(out_1, dim=-1)
    out_2 = F.normalize(out_2, dim=-1)
    out = torch.cat([out_1, out_2], dim=0)
    neg = torch.exp(torch.mm(out, out.t().contiguous()) / temperature)
    mask = torch.ones((batch_size, 2 * batch_size), dtype=bool)
    for i in range(batch_size):
        mask[i, i] = 0
        mask[i, i + batch_size] = 0
    mask = torch.cat((mask, mask), 0).to(out.device)
    neg = neg.masked_select(mask).view(2 * batch_size, -1)

    pos = torch.exp(torch.sum(out_1 * out_2, dim=-1) / temperature)
    pos = torch.cat([pos, pos], dim=0)

    N = batch_size * 2 - 2
    imp = (beta * neg.log()).exp()
    reweight_neg = (imp * neg).sum(dim=-1) / imp.mean(dim=-1)
    Ng = (-tau_plus * N * pos + reweight_neg) / (1 - tau_plus)
    Ng_clamped = torch.clamp(Ng, min=N * np.e ** (-1 / temperature))
    loss = (-torch.log(pos / (pos + Ng_clamped))).mean()
    return loss, bool((Ng < Ng_clamped).any())


def _pair(batch_size=16, dim=32, dtype=torch.float64, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randn(batch_size, dim, generator=g, dtype=dtype),
        torch.randn(batch_size, dim, generator=g, dtype=dtype),
    )


# --- loss correctness -----------------------------------------------------


@pytest.mark.parametrize("temperature", [0.1, 0.5, 1.0])
@pytest.mark.parametrize("batch_size", [2, 8, 64])
def test_reduces_to_ntxent(temperature, batch_size):
    z_i, z_j = _pair(batch_size, dtype=torch.float32)
    hcl = HCLLoss(temperature=temperature, beta=0.0, tau_plus=0.0)(z_i, z_j)
    ntxent = NTXEntLoss(temperature=temperature)(z_i, z_j)
    torch.testing.assert_close(hcl, ntxent, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("temperature", [0.2, 0.5, 1.0])
@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0, 2.0, 6.0])
@pytest.mark.parametrize("tau_plus", [0.0, 0.1, 0.5])
def test_matches_official_implementation(temperature, beta, tau_plus):
    z_i, z_j = _pair(batch_size=16)
    ours = HCLLoss(temperature=temperature, beta=beta, tau_plus=tau_plus)(z_i, z_j)
    ref, _ = official_hcl_criterion(z_i, z_j, tau_plus, 16, beta, temperature)
    torch.testing.assert_close(ours, ref, rtol=1e-10, atol=1e-10)


def test_matches_official_when_clamp_is_active():
    # Nearly identical views make the debiasing term exceed the negatives term,
    # which is exactly when the official lower clamp kicks in.
    z_i, _ = _pair(batch_size=16)
    z_j = z_i + 1e-3 * torch.randn_like(z_i)
    ours = HCLLoss(temperature=0.5, beta=1.0, tau_plus=0.5)(z_i, z_j)
    ref, clamp_active = official_hcl_criterion(z_i, z_j, 0.5, 16, 1.0, 0.5)
    assert clamp_active
    torch.testing.assert_close(ours, ref, rtol=1e-10, atol=1e-10)


def test_debiased_special_case_matches_official():
    z_i, z_j = _pair(batch_size=32)
    ours = HCLLoss(temperature=0.5, beta=0.0, tau_plus=0.1)(z_i, z_j)
    ref, _ = official_hcl_criterion(z_i, z_j, 0.1, 32, 0.0, 0.5)
    torch.testing.assert_close(ours, ref, rtol=1e-10, atol=1e-10)


def test_stable_where_official_overflows():
    z_i, z_j = _pair(batch_size=32, dtype=torch.float32)
    z_i, z_j = z_i.requires_grad_(), z_j.requires_grad_()
    # A near-duplicate negative at low temperature overflows exp(s / t) in float32.
    with torch.no_grad():
        z_i[1] = z_i[0]

    ref, _ = official_hcl_criterion(z_i, z_j, 0.1, 32, 6.0, 0.02)
    assert not torch.isfinite(ref)

    loss = HCLLoss(temperature=0.02, beta=6.0, tau_plus=0.1)(z_i, z_j)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(z_i.grad).all() and torch.isfinite(z_j.grad).all()


def test_loss_increases_with_hardness():
    # The reweighted negatives term is a weighted mean of exp(s) with weights
    # proportional to exp(beta * s), so it can only grow as beta grows.
    z_i, z_j = _pair(batch_size=32)
    losses = [
        HCLLoss(temperature=0.5, beta=beta, tau_plus=0.0)(z_i, z_j).item()
        for beta in [0.0, 0.5, 1.0, 2.0, 4.0]
    ]
    assert all(a < b for a, b in zip(losses, losses[1:]))


def test_symmetric_in_views():
    z_i, z_j = _pair()
    loss_fn = HCLLoss()
    torch.testing.assert_close(loss_fn(z_i, z_j), loss_fn(z_j, z_i))


def test_invariant_to_projection_scale():
    z_i, z_j = _pair()
    loss_fn = HCLLoss()
    torch.testing.assert_close(loss_fn(z_i, z_j), loss_fn(3.0 * z_i, 0.5 * z_j))


def test_gradients_reach_both_views():
    z_i, z_j = _pair(dtype=torch.float32)
    z_i.requires_grad_()
    z_j.requires_grad_()
    HCLLoss()(z_i, z_j).backward()
    assert z_i.grad.abs().sum() > 0
    assert z_j.grad.abs().sum() > 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"temperature": 0.0},
        {"temperature": -0.5},
        {"beta": -1.0},
        {"tau_plus": 1.0},
        {"tau_plus": -0.1},
    ],
)
def test_invalid_hyperparameters_raise(kwargs):
    with pytest.raises(ValueError):
        HCLLoss(**kwargs)


@pytest.mark.parametrize(
    "shapes",
    [((8, 16), (8, 32)), ((8, 16), (4, 16)), ((16,), (16,))],
)
def test_invalid_input_shapes_raise(shapes):
    with pytest.raises(ValueError):
        HCLLoss()(torch.randn(*shapes[0]), torch.randn(*shapes[1]))


def test_single_sample_batch_raises():
    with pytest.raises(ValueError):
        HCLLoss()(torch.randn(1, 16), torch.randn(1, 16))


# --- distributed ----------------------------------------------------------


def _two_rank_hcl(rank, rendezvous):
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
        # Every rank builds the same global batch and keeps its own half, so the
        # single-process official loss on the full batch is the reference.
        z_i, z_j = _pair(batch_size=8, dim=16)
        ref_i, ref_j = z_i.clone().requires_grad_(), z_j.clone().requires_grad_()
        expected, _ = official_hcl_criterion(ref_i, ref_j, 0.1, 8, 1.0, 0.5)
        expected.backward()

        rows = slice(4 * rank, 4 * rank + 4)
        local_i = z_i[rows].clone().requires_grad_()
        local_j = z_j[rows].clone().requires_grad_()
        loss = HCLLoss(temperature=0.5, beta=1.0, tau_plus=0.1)(local_i, local_j)

        # Each rank averages over its own anchors (same count on both ranks),
        # so the mean over ranks is the global loss.
        mean_loss = loss.detach().clone()
        dist.all_reduce(mean_loss)
        torch.testing.assert_close(mean_loss / 2, expected.detach())

        loss.backward()
        # Both ranks consume the gathered negatives, so backward sums the
        # gradients of the two rank losses: twice the global loss's gradient.
        torch.testing.assert_close(local_i.grad, 2 * ref_i.grad[rows])
        torch.testing.assert_close(local_j.grad, 2 * ref_j.grad[rows])
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo unavailable")
def test_two_rank_loss_and_gradients_match_single_process(tmp_path):
    torch.multiprocessing.spawn(
        _two_rank_hcl,
        args=((tmp_path / "two-rank-rendezvous").as_uri(),),
        nprocs=2,
        join=True,
    )


# --- method class and integration ----------------------------------------


def _tiny_backbone():
    return nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 32))


def _two_view_batch(batch_size=4):
    return {
        "views": [
            {
                "image": torch.randn(batch_size, 3, 8, 8),
                "label": torch.arange(batch_size),
            }
            for _ in range(2)
        ]
    }


def test_method_train_forward():
    model = HCL(encoder_name=_tiny_backbone(), projector_dims=(16, 8))
    model.train()
    out = model(_two_view_batch(), stage="fit")

    assert out["loss"].ndim == 0 and torch.isfinite(out["loss"])
    assert out["embedding"].shape == (8, 32)
    assert out["label"].shape == (8,)
    out["loss"].backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()
    )


def test_method_accepts_positional_stage():
    # OnlineProbe calls ``fn(batch, stage)`` positionally.
    torch.manual_seed(0)
    model = HCL(encoder_name=_tiny_backbone(), projector_dims=(16, 8)).train()
    batch = _two_view_batch()
    torch.manual_seed(1)
    keyword = model(batch, stage="fit")
    torch.manual_seed(1)
    positional = model(batch, "fit")
    torch.testing.assert_close(positional["loss"], keyword["loss"])
    torch.testing.assert_close(positional["embedding"], keyword["embedding"])


def test_method_eval_forward_returns_embedding_only():
    model = HCL(encoder_name=_tiny_backbone(), projector_dims=(16, 8))
    model.eval()
    out = model({"image": torch.randn(4, 3, 8, 8)}, stage="validate")

    assert out["embedding"].shape == (4, 32)
    assert "loss" not in out


def test_method_loss_matches_hcl_loss_on_its_projections():
    model = HCL(encoder_name=_tiny_backbone(), projector_dims=(16, 8), beta=2.0)
    model.train()
    batch = _two_view_batch()
    out = model(batch, stage="fit")

    z1, z2 = (model.projector(model.backbone(v["image"])) for v in batch["views"])
    torch.testing.assert_close(out["loss"], HCLLoss(beta=2.0)(z1, z2))


def test_replacing_hcl_loss_changes_the_training_loss():
    # ``hcl_loss`` is the registered module; ``simclr_loss`` (read by
    # ``forward.simclr``) is an alias, so replacing ``hcl_loss`` must take effect.
    model = HCL(encoder_name=_tiny_backbone(), projector_dims=(16, 8))
    model.train()
    batch = _two_view_batch()
    model.hcl_loss = HCLLoss(temperature=0.1, beta=3.0)
    out = model(batch, stage="fit")

    z1, z2 = (model.projector(model.backbone(v["image"])) for v in batch["views"])
    torch.testing.assert_close(out["loss"], HCLLoss(temperature=0.1, beta=3.0)(z1, z2))
    assert [n for n, _ in model.named_children()].count("hcl_loss") == 1
    assert "simclr_loss" not in dict(model.named_children())


def test_method_uses_official_projector_hyperparameters_and_optimizer():
    model = HCL(encoder_name=_tiny_backbone(), temperature=0.3, beta=2.0, tau_plus=0.2)
    layers = list(model.projector)

    assert isinstance(layers[0], nn.Linear) and layers[0].bias is None
    assert isinstance(layers[1], nn.BatchNorm1d)
    assert isinstance(layers[2], nn.ReLU)
    assert isinstance(layers[3], nn.Linear) and layers[3].out_features == 128
    loss = model.hcl_loss
    assert (loss.temperature, loss.beta, loss.tau_plus) == (0.3, 2.0, 0.2)
    assert model.simclr_loss is model.hcl_loss
    assert model.optim["optimizer"] == {
        "type": "Adam",
        "lr": 1e-3,
        "weight_decay": 1e-6,
    }
    assert model.optim["scheduler"]["type"] == "ConstantLR"
    assert model.optim["scheduler"]["factor"] == 1.0


def test_tensor_api_matches_official_loss_and_eval_contract():
    torch.manual_seed(0)
    model = HCL(encoder_name=_tiny_backbone(), projector_dims=(16, 8), beta=2.0)
    model = model.double().train()
    v1 = torch.randn(4, 3, 8, 8, dtype=torch.float64)
    v2 = torch.randn(4, 3, 8, 8, dtype=torch.float64)

    out = model(v1, v2)
    h1, h2 = model.backbone(v1), model.backbone(v2)
    z1, z2 = model.projector(h1), model.projector(h2)
    ref, _ = official_hcl_criterion(z1, z2, 0.1, 4, 2.0, 0.5)
    torch.testing.assert_close(out.loss, ref, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(out.embedding, torch.cat([h1, h2]))
    # The tensor call returns the forward function's dict (no projection field).
    assert "projection" not in out

    params = [p for p in model.parameters() if p.requires_grad]
    grads = torch.autograd.grad(out.loss, params, retain_graph=True)
    ref_grads = torch.autograd.grad(ref, params)
    for g, r in zip(grads, ref_grads):
        torch.testing.assert_close(g, r, rtol=1e-8, atol=1e-10)

    model.eval()
    out = model(v1)
    assert out.embedding.shape == (4, 32) and "projection" not in out
    assert out.loss is None

    with pytest.raises(ValueError, match="stage"):
        model(_two_view_batch())


class _TwoViewDataset(Dataset):
    def __init__(self, n=8):
        g = torch.Generator().manual_seed(0)
        self.images = torch.randn(n, 3, 8, 8, generator=g)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]
        views = [image + 0.1 * torch.randn_like(image) for _ in range(2)]
        return {"views": [{"image": v, "label": idx % 2} for v in views]}


class _RecordTrainStart(pl.Callback):
    def on_train_start(self, trainer, pl_module):
        self.global_step = trainer.global_step
        self.projector_weight = pl_module.projector[0].weight.detach().clone()


def _fit(model, max_epochs, ckpt_path=None):
    recorder = _RecordTrainStart()
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=max_epochs,
        callbacks=[recorder],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )
    manager = spt.Manager(
        trainer=trainer,
        module=model,
        data=spt.data.DataModule(
            train=DataLoader(_TwoViewDataset(), batch_size=4, drop_last=True)
        ),
        seed=0,
        ckpt_path=ckpt_path,
        weights_only=ckpt_path is None,
    )
    manager()
    return manager, recorder


def test_trains_with_manager_and_resumes_from_checkpoint(monkeypatch):
    for key in list(os.environ):
        if key.startswith("SLURM_"):
            monkeypatch.delenv(key)
    # Other tests switch the global requeue checkpoint off without restoring it;
    # this test needs the default (``last.ckpt`` saved in the run directory).
    cfg = get_config()
    monkeypatch.setattr(cfg, "_requeue_checkpoint", True)
    monkeypatch.setattr(cfg, "_requeue_checkpoint_every_n_steps", 0)

    model = HCL(encoder_name=_tiny_backbone(), projector_dims=(16, 8))
    initial_weight = model.projector[0].weight.detach().clone()
    manager, _ = _fit(model, max_epochs=1)

    assert manager._trainer.global_step == 2
    assert not torch.equal(model.projector[0].weight, initial_weight)
    ckpt = manager._run_dir / "checkpoints" / "last.ckpt"
    assert ckpt.is_file()

    resumed = HCL(encoder_name=_tiny_backbone(), projector_dims=(16, 8))
    resumed_manager, start = _fit(resumed, max_epochs=2, ckpt_path=str(ckpt))

    # Training restarts from the checkpoint's step and weights, then continues.
    assert start.global_step == 2
    torch.testing.assert_close(start.projector_weight, model.projector[0].weight)
    assert resumed_manager._trainer.global_step == 4


class _EvalDataset(Dataset):
    def __len__(self):
        return 8

    def __getitem__(self, idx):
        g = torch.Generator().manual_seed(idx)
        return {"image": torch.randn(3, 8, 8, generator=g), "label": idx % 2}


def test_trains_with_online_probe(monkeypatch):
    # OnlineProbe calls the module's forward with a positional stage.
    for key in list(os.environ):
        if key.startswith("SLURM_"):
            monkeypatch.delenv(key)
    model = HCL(encoder_name=_tiny_backbone(), projector_dims=(16, 8))
    probe = spt.callbacks.OnlineProbe(
        model,
        name="probe",
        input="embedding",
        target="label",
        probe=nn.Linear(32, 2),
        loss=nn.CrossEntropyLoss(),
        metrics={"acc": torchmetrics.classification.MulticlassAccuracy(2)},
    )
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        callbacks=[probe],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        enable_checkpointing=False,
        num_sanity_val_steps=0,
    )
    spt.Manager(
        trainer=trainer,
        module=model,
        data=spt.data.DataModule(
            train=DataLoader(_TwoViewDataset(), batch_size=4, drop_last=True),
            val=DataLoader(_EvalDataset(), batch_size=4),
        ),
        seed=0,
    )()

    assert trainer.global_step == 2
    assert torch.isfinite(trainer.callback_metrics["fit/loss"])
    assert "eval/probe_acc" in trainer.callback_metrics
    # Default recipe: Adam at a constant learning rate (no decay).
    optimizer = trainer.optimizers[0]
    assert isinstance(optimizer, torch.optim.Adam)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-3)


def test_drop_in_loss_for_simclr_forward():
    module = spt.Module(
        backbone=nn.Linear(8, 16),
        projector=nn.Linear(16, 4),
        forward=forward.simclr,
        simclr_loss=HCLLoss(),
    )
    views = [{"image": torch.randn(6, 8), "label": torch.arange(6)} for _ in range(2)]

    module.train()
    out = module.forward({"views": views}, stage="train")
    assert torch.isfinite(out["loss"])
    assert out["embedding"].shape == (12, 16)

    module.eval()
    out = module.forward(
        {"image": torch.randn(6, 8), "label": torch.arange(6)}, stage="val"
    )
    assert "loss" not in out
    assert out["embedding"].shape == (6, 16)
