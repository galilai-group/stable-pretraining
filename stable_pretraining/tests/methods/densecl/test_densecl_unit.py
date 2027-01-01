"""Tests for DenseCL forward functions, modules, and checkpoint behavior."""

import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning.pytorch as pl
import stable_pretraining as spt

from stable_pretraining.forward import densecl
from stable_pretraining.methods.densecl.loss import (
    DenseCLLoss,
    dense_contrastive_loss,
    dense_correspondence,
    global_contrastive_loss,
)
from stable_pretraining.methods.densecl import DenseCL
from stable_pretraining.callbacks.queues import OrderedQueue
from stable_pretraining.callbacks.queue import OnlineQueue
from lightning.pytorch.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader, Dataset

pytestmark = pytest.mark.unit

B, D, K, H, W = 4, 32, 8, 4, 4
S2 = H * W
TEMP = 0.2


@pytest.fixture(autouse=True)
def _reset_online_queue_registry():
    """Prevent shared OnlineQueue state from leaking between tests."""
    original_shared_queues = OnlineQueue._shared_queues
    original_queue_info = OnlineQueue._queue_info
    original_owner_trainer_id = OnlineQueue._owner_trainer_id

    OnlineQueue._shared_queues = {}
    OnlineQueue._queue_info = {}
    OnlineQueue._owner_trainer_id = None

    yield

    OnlineQueue._shared_queues = original_shared_queues
    OnlineQueue._queue_info = original_queue_info
    OnlineQueue._owner_trainer_id = original_owner_trainer_id


def _make_plain_densecl_module():
    backbone = nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=3, padding=1),
        nn.BatchNorm2d(8),
        nn.ReLU(),
        nn.Conv2d(8, 8, kernel_size=3, padding=1),
        nn.ReLU(),
    )

    global_projector = nn.Linear(8, 16)
    local_projector = nn.Conv2d(8, 16, kernel_size=1)

    momentum_backbone = copy.deepcopy(backbone)
    momentum_global_projector = copy.deepcopy(global_projector)
    momentum_local_projector = copy.deepcopy(local_projector)

    callbacks = [
        OnlineQueue(key="densecl_global_queue", queue_length=32, dim=16),
        OnlineQueue(key="densecl_dense_queue", queue_length=32, dim=16),
    ]

    for module in (
        momentum_backbone,
        momentum_global_projector,
        momentum_local_projector,
    ):
        for parameter in module.parameters():
            parameter.requires_grad_(False)

    return spt.Module(
        forward=densecl,
        backbone=backbone,
        global_projector=global_projector,
        local_projector=local_projector,
        momentum_backbone=momentum_backbone,
        momentum_global_projector=momentum_global_projector,
        momentum_local_projector=momentum_local_projector,
        densecl_loss=DenseCLLoss(
            temperature=0.2,
            dense_loss_weight=0.5,
        ),
        momentum=0.9,
        queue_length=32,
        callbacks=callbacks,
        optim={"optimizer": {"type": "SGD", "lr": 0.01}},
    )


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def _loss_inputs(with_grad=False):
    t = dict(
        q=torch.randn(B, D),
        k=torch.randn(B, D),
        r=torch.randn(B, D, H, W),
        t=torch.randn(B, D, H, W),
        feat_q=torch.randn(B, K, H, W),
        feat_k=torch.randn(B, K, H, W),
    )
    if with_grad:
        for v in t.values():
            v.requires_grad_()
    return t


# Dense correspondence
def test_correspondence_identity_for_identical_maps():
    feat = torch.randn(B, K, H, W)
    idx = dense_correspondence(feat, feat)
    assert idx.shape == (B, S2)
    assert torch.equal(idx, torch.arange(S2).expand(B, S2))


def test_correspondence_recovers_permutation():
    feat_q = torch.randn(B, K, H, W)
    perm = torch.randperm(S2)
    feat_k = feat_q.flatten(2)[:, :, perm].reshape(
        B, K, H, W
    )  # key location p holds query location perm[p]
    idx = dense_correspondence(feat_q, feat_k)
    assert torch.equal(idx, torch.argsort(perm).expand(B, S2))


def test_correspondence_is_integer_and_detached():
    feat_q = torch.randn(B, K, H, W, requires_grad=True)
    idx = dense_correspondence(feat_q, torch.randn(B, K, H, W))
    assert idx.dtype == torch.long
    assert not idx.requires_grad


# Global loss
def test_global_loss_in_batch_matches_manual():
    q, k = torch.randn(2, D), torch.randn(2, D)
    qn, kn = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
    expected = []
    for i in range(2):
        j = 1 - i  # the only negative once the own image is excluded
        pos = torch.exp((qn[i] @ kn[i]) / TEMP)
        neg = torch.exp((qn[i] @ kn[j]) / TEMP)
        expected.append(-torch.log(pos / (pos + neg)))
    expected = torch.stack(expected).mean()
    got = global_contrastive_loss(q, k, k, TEMP, exclude_self=True)
    assert torch.allclose(got, expected, atol=1e-5)


def test_global_loss_with_queue_matches_manual():
    q, k, queue = torch.randn(3, D), torch.randn(3, D), torch.randn(10, D)
    qn, kn, qu = (F.normalize(x, dim=-1) for x in (q, k, queue))
    pos = torch.exp((qn * kn).sum(-1) / TEMP)
    neg = torch.exp(qn @ qu.T / TEMP).sum(-1)
    expected = (-torch.log(pos / (pos + neg))).mean()
    got = global_contrastive_loss(q, k, queue, TEMP, exclude_self=False)
    assert torch.allclose(got, expected, atol=1e-5)


# Dense loss
def _manual_dense(r, t_all, idx, t_neg, exclude_self):
    r, t_all, t_neg = (F.normalize(x, dim=-1) for x in (r, t_all, t_neg))
    terms = []
    for b in range(r.size(0)):
        for s in range(r.size(1)):
            pos = torch.exp(r[b, s] @ t_all[b, idx[b, s]] / TEMP)
            neg_ids = [n for n in range(t_neg.size(0)) if not (exclude_self and n == b)]
            neg = sum(torch.exp(r[b, s] @ t_neg[n] / TEMP) for n in neg_ids)
            terms.append(-torch.log(pos / (pos + neg)))
    return torch.stack(terms).mean()


def test_dense_loss_with_queue_matches_manual():
    r, t_all = torch.randn(2, 3, D), torch.randn(2, 3, D)
    idx = torch.tensor([[2, 0, 1], [1, 1, 0]])
    t_neg = torch.randn(5, D)
    got = dense_contrastive_loss(r, t_all, idx, t_neg, TEMP, exclude_self=False)
    assert torch.allclose(got, _manual_dense(r, t_all, idx, t_neg, False), atol=1e-5)


def test_dense_loss_exclude_self_matches_manual():
    r, t_all = torch.randn(2, 3, D), torch.randn(2, 3, D)
    idx = torch.tensor([[2, 0, 1], [1, 1, 0]])
    t_neg = torch.randn(2, D)  # one pooled vector per image in the batch
    got = dense_contrastive_loss(r, t_all, idx, t_neg, TEMP, exclude_self=True)
    assert torch.allclose(got, _manual_dense(r, t_all, idx, t_neg, True), atol=1e-5)


# DenseCLLoss
def test_loss_is_finite_nonnegative_scalar():
    loss = DenseCLLoss(TEMP, 0.5)(**_loss_inputs())
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert loss.item() >= 0


@pytest.mark.parametrize("lam", [0.0, 0.3, 1.0])
def test_loss_combines_parts_with_lambda(lam):
    loss, parts = DenseCLLoss(TEMP, lam)(**_loss_inputs(), return_parts=True)
    expected = (1 - lam) * parts["loss_global"] + lam * parts["loss_dense"]
    assert torch.allclose(loss, expected, atol=1e-6)


def test_queue_path_runs():
    loss = DenseCLLoss(TEMP, 0.5)(
        **_loss_inputs(),
        queue_global=torch.randn(32, D),
        queue_dense=torch.randn(32, D),
    )
    assert loss.ndim == 0 and torch.isfinite(loss)


def test_partial_queue_falls_back_to_in_batch():
    fn, inputs = DenseCLLoss(TEMP, 0.5), _loss_inputs()
    assert torch.allclose(fn(**inputs), fn(**inputs, queue_global=torch.randn(32, D)))


def test_aligned_views_score_lower_than_unrelated_views():
    fn = DenseCLLoss(TEMP, 0.5)
    g, dn, f = torch.randn(B, D), torch.randn(B, D, H, W), torch.randn(B, K, H, W)
    aligned = fn(g, g, dn, dn, f, f)
    unrelated = fn(torch.randn(B, D), g, torch.randn(B, D, H, W), dn, f, f)
    assert aligned < unrelated


def test_gradients_reach_queries_but_not_keys():
    inputs = _loss_inputs(with_grad=True)
    DenseCLLoss(TEMP, 0.5)(**inputs).backward()
    for name in ("q", "r"):
        assert inputs[name].grad is not None
        assert torch.isfinite(inputs[name].grad).all()
    for name in ("k", "t", "feat_q", "feat_k"):
        assert inputs[name].grad is None


# Numerical stability on extreme inputs
def _scaled_inputs(scale):
    base = _loss_inputs()
    return {name: (v * scale).requires_grad_() for name, v in base.items()}


@pytest.mark.parametrize("scale", [0.0, 1e-20, 1e-6, 1e6, 1e15])
@pytest.mark.parametrize("use_queue", [False, True])
def test_loss_and_grads_finite_on_extreme_inputs(scale, use_queue):
    inputs = _scaled_inputs(scale)
    extra = {}
    if use_queue:
        extra = dict(
            queue_global=torch.randn(32, D) * scale,
            queue_dense=torch.randn(32, D) * scale,
        )
    loss = DenseCLLoss(TEMP, 0.5)(**inputs, **extra)
    assert torch.isfinite(loss)
    loss.backward()
    for name in ("q", "r"):
        assert torch.isfinite(inputs[name].grad).all()


def test_loss_finite_with_single_image_batch():
    # In-batch mode masks the only negative, so every negative logit is -inf.
    inputs = {
        name: v[:1].clone().requires_grad_() for name, v in _loss_inputs().items()
    }
    loss = DenseCLLoss(TEMP, 0.5)(**inputs)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(inputs["q"].grad).all()


# Forward function
class _Host(nn.Module):
    """Minimal stand-in exposing exactly what `densecl` expects from its module."""

    def __init__(self, k=K, d=16, momentum=0.9, queue_size=16):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, k, kernel_size=4, stride=4), nn.ReLU()
        )
        self.momentum_backbone = copy.deepcopy(self.backbone)
        self.global_projector = nn.Linear(k, d)
        self.local_projector = nn.Conv2d(k, d, kernel_size=1)
        self.momentum_global_projector = copy.deepcopy(self.global_projector)
        self.momentum_local_projector = copy.deepcopy(self.local_projector)

        for module in (
            self.momentum_backbone,
            self.momentum_global_projector,
            self.momentum_local_projector,
        ):
            for p in module.parameters():
                p.requires_grad = False
            module.eval()

        self.densecl_loss = DenseCLLoss(TEMP, 0.5)
        self.momentum = momentum
        self.queue_size = queue_size

        self.callbacks_modules = nn.ModuleDict(
            {
                "densecl_global_queue": OrderedQueue(
                    queue_size, shape=(d,), dtype=torch.float32
                ),
                "densecl_dense_queue": OrderedQueue(
                    queue_size, shape=(d,), dtype=torch.float32
                ),
            }
        )
        self.logged = {}

    def log(self, name, value, *args, **kwargs):
        """Stand-in for LightningModule.log."""
        self.logged[name] = value

    def log_dict(self, metrics, *args, **kwargs):
        """Stand-in for LightningModule.log_dict."""
        self.logged.update(metrics)


def _two_views(with_label=True):
    views = []
    for _ in range(2):
        v = {"image": torch.randn(B, 3, 16, 16)}  # 16x16 to 4x4 feature map
        if with_label:
            v["label"] = torch.randint(0, 10, (B,))
        views.append(v)
    return {"views": views}  # dict form, as _get_views_list expects


def test_forward_train_returns_loss_embedding_label():
    host = _Host().train()
    out = densecl(host, _two_views(), "fit")
    assert out["loss"].ndim == 0 and torch.isfinite(out["loss"])
    assert out["embedding"].shape == (2 * B, K)
    assert not out["embedding"].requires_grad
    assert out["label"].shape == (2 * B,)
    assert host.logged  # densecl logged something during training


def test_forward_train_without_labels_omits_label():
    out = densecl(_Host().train(), _two_views(with_label=False), "fit")
    assert "label" not in out


def test_forward_backward_updates_online_only():
    host = _Host().train()
    densecl(host, _two_views(), "fit")["loss"].backward()
    online = [
        *host.backbone.parameters(),
        *host.global_projector.parameters(),
        *host.local_projector.parameters(),
    ]
    momentum = [
        *host.momentum_backbone.parameters(),
        *host.momentum_global_projector.parameters(),
        *host.momentum_local_projector.parameters(),
    ]
    assert all(p.grad is not None for p in online)
    assert all(p.grad is None for p in momentum)


def test_forward_eval_single_view_returns_embedding_only():
    host = _Host().eval()
    out = densecl(host, {"image": torch.randn(B, 3, 16, 16)}, "validate")
    assert "loss" not in out
    assert out["embedding"].shape == (B, K)


def test_momentum_encoder_updates_in_training_only():
    host = _Host(momentum=0.9).train()
    with torch.no_grad():
        for p in host.backbone.parameters():
            p.add_(1.0)  # make online and target differ
    before = [p.clone() for p in host.momentum_backbone.parameters()]

    densecl(host, _two_views(), "fit")  # self.training is True -> EMA step
    for old, target, online in zip(
        before, host.momentum_backbone.parameters(), host.backbone.parameters()
    ):
        assert torch.allclose(target, 0.9 * old + 0.1 * online, atol=1e-6)

    host.eval()
    frozen = [p.clone() for p in host.momentum_backbone.parameters()]
    densecl(host, _two_views(), "validate")  # self.training is False -> no EMA step
    for old, target in zip(frozen, host.momentum_backbone.parameters()):
        assert torch.equal(old, target)


def test_momentum_heads_follow_ema():
    host = _Host(momentum=0.9).train()
    online = [*host.global_projector.parameters(), *host.local_projector.parameters()]
    target = [
        *host.momentum_global_projector.parameters(),
        *host.momentum_local_projector.parameters(),
    ]
    with torch.no_grad():
        for p in online:
            p.add_(1.0)  # make online and target differ
    before = [p.clone() for p in target]

    densecl(host, _two_views(), "fit")
    for old, tgt, only in zip(before, target, online):
        assert torch.allclose(tgt, 0.9 * old + 0.1 * only, atol=1e-6)


def test_forward_enqueues_keys_and_advances_pointer():
    host = _Host().train()
    queue = host.callbacks_modules["densecl_global_queue"]
    queue_before = queue.get().clone()

    densecl(host, _two_views(), "fit")

    n = 2 * B
    queued = queue.get()

    assert int(queue.pointer) == n
    assert queued.shape == (n, 16)
    assert not torch.equal(queued, queue_before)
    assert torch.isfinite(queued).all()
    assert queued.abs().sum() > 0


def test_queue_pointer_wraps_around():
    host = _Host(queue_size=16).train()
    queue = host.callbacks_modules["densecl_global_queue"]

    for _ in range(3):  # 3 * 8 = 24 keys into a 16-slot queue
        densecl(host, _two_views(), "fit")

    assert int(queue.pointer) == 8
    assert bool(queue.filled)
    assert queue.get().shape == (16, 16)


def test_eval_leaves_queue_untouched():
    host = _Host().eval()
    global_queue = host.callbacks_modules["densecl_global_queue"]
    dense_queue = host.callbacks_modules["densecl_dense_queue"]

    global_before = global_queue.get().clone()
    dense_before = dense_queue.get().clone()

    densecl(host, _two_views(), "validate")

    assert int(global_queue.pointer) == 0
    assert int(dense_queue.pointer) == 0
    assert torch.equal(global_queue.get(), global_before)
    assert torch.equal(dense_queue.get(), dense_before)


def test_negative_queue_size_raises():
    with pytest.raises(ValueError, match="queue_length must be non-negative"):
        DenseCL(encoder_name=nn.Identity(), queue_length=-1)


@pytest.mark.parametrize("momentum", [-0.1, 1.0, 1.1])
def test_invalid_momentum_raises(momentum):
    with pytest.raises(ValueError, match="momentum must be in"):
        DenseCL(encoder_name=nn.Identity(), momentum=momentum)


# The real DenseCL module
def _make_model(queue_size=16):
    backbone = nn.Sequential(nn.Conv2d(3, K, kernel_size=4, stride=4), nn.ReLU())
    model = DenseCL(backbone, projector_dims=(K, 16), queue_length=queue_size)
    model.log = lambda *args, **kwargs: None  # no Trainer attached in a unit test
    return model.train()


def _trainable(model):
    return [p for p in model.parameters() if p.requires_grad]


def test_real_model_forward_backward():
    model = _make_model()
    out = model(_two_views(), stage="fit")
    assert torch.isfinite(out["loss"])
    out["loss"].backward()

    for module in (
        model.backbone,
        model.global_projector,
        model.local_projector,
    ):
        grads = [p.grad for p in module.parameters() if p.requires_grad]
        assert grads
        assert all(g is not None for g in grads)
        assert sum(g.abs().sum().item() for g in grads) > 0
    for module in (
        model.momentum_backbone,
        model.momentum_global_projector,
        model.momentum_local_projector,
    ):
        assert all(p.grad is None for p in module.parameters())


def test_real_model_loss_stays_finite_over_steps():
    model = _make_model()
    opt = torch.optim.AdamW(_trainable(model), lr=1e-3)
    for _ in range(5):
        opt.zero_grad()
        loss = model(_two_views(), stage="fit")["loss"]
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
    global_queue = model.callbacks_modules["densecl_global_queue"]
    dense_queue = model.callbacks_modules["densecl_dense_queue"]

    assert int(global_queue.pointer) == (5 * 2 * B) % model.queue_length
    assert int(dense_queue.pointer) == (5 * 2 * B) % model.queue_length


def test_real_model_checkpoint_roundtrip(tmp_path):
    model = _make_model()
    opt = torch.optim.AdamW(_trainable(model), lr=1e-3)
    for _ in range(3):
        opt.zero_grad()
        model(_two_views(), stage="fit")["loss"].backward()
        opt.step()

    path = tmp_path / "ckpt.pt"
    torch.save(model.state_dict(), path)

    restored = _make_model()
    restored.load_state_dict(torch.load(path), strict=True)

    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, restored.state_dict()[name]), name
    state = model.state_dict()
    assert any(k.startswith("callbacks_modules.densecl_global_queue.") for k in state)
    assert any(k.startswith("callbacks_modules.densecl_dense_queue.") for k in state)
    assert any(k.startswith("momentum_backbone.") for k in state)
    assert any(k.startswith("momentum_global_projector.") for k in state)
    assert any(k.startswith("momentum_local_projector.") for k in state)

    # Training must continue from the restored state.
    assert torch.isfinite(restored(_two_views(), stage="fit")["loss"])


class _ManagerDataset(Dataset):
    """Tiny two-view dataset for exercising DenseCL through Manager."""

    def __init__(self):
        self.images = torch.randn(2, 2, 3, 16, 16)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return {
            "views": [
                {"image": self.images[idx, 0]},
                {"image": self.images[idx, 1]},
            ]
        }


class _ManagerData(pl.LightningDataModule):
    def __init__(self):
        super().__init__()
        self.dataset = _ManagerDataset()

    def train_dataloader(self):
        return DataLoader(
            self.dataset,
            batch_size=2,
            shuffle=False,
            num_workers=0,
        )


def _make_manager_model():
    backbone = nn.Sequential(
        nn.Conv2d(3, K, kernel_size=4, stride=4),
        nn.ReLU(),
    )
    return DenseCL(backbone, projector_dims=(K, 16), queue_length=16)


def test_plain_spt_module_densecl_training():
    module = _make_plain_densecl_module()

    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        limit_train_batches=1,
        num_sanity_val_steps=0,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )

    spt.Manager(
        trainer=trainer,
        module=module,
        data=_ManagerData(),
    )()

    assert trainer.global_step == 1

    # Queues are created lazily by the plain spt.Module.
    global_queue = OnlineQueue._shared_queues[module._densecl_global_queue_callback.key]
    dense_queue = OnlineQueue._shared_queues[module._densecl_dense_queue_callback.key]

    for queue in (global_queue, dense_queue):
        assert int(queue.pointer) == 4
        assert queue.get().shape == (4, 16)
        assert torch.isfinite(queue.get()).all()


def test_manager_checkpoint_resume(tmp_path):
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_callback = ModelCheckpoint(
        dirpath=str(checkpoint_dir),
        filename="densecl-{epoch}",
        save_last=True,
        save_top_k=0,
    )

    data = _ManagerData()

    # First run: train DenseCL and save a full Lightning checkpoint.
    model = _make_manager_model()
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        limit_train_batches=1,
        num_sanity_val_steps=0,
        callbacks=[checkpoint_callback],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )

    spt.Manager(
        trainer=trainer,
        module=model,
        data=data,
    )()

    checkpoint_paths = list(tmp_path.rglob("last.ckpt"))
    assert len(checkpoint_paths) == 1
    checkpoint_path = checkpoint_paths[0]
    assert trainer.global_step == 1

    # Verify the checkpoint contains optimizer state, not just model weights.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    assert checkpoint["optimizer_states"]

    # Second run: restore the model and optimizer, then continue training.
    restored_model = _make_manager_model()
    resumed_trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=2,
        limit_train_batches=1,
        num_sanity_val_steps=0,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )

    spt.Manager(
        trainer=resumed_trainer,
        module=restored_model,
        data=data,
        ckpt_path=str(checkpoint_path),
        weights_only=False,
    )()

    # Training continued from the previous global step.
    assert resumed_trainer.global_step == 2

    # Both DenseCL queues were restored and updated during resumed training.
    global_queue = restored_model.callbacks_modules["densecl_global_queue"]
    dense_queue = restored_model.callbacks_modules["densecl_dense_queue"]

    assert int(global_queue.pointer) == 8
    assert int(dense_queue.pointer) == 8

    # The resumed optimizer has state after continuing the training run.
    assert resumed_trainer.optimizers[0].state


# Canonical class API: forward(view1, view2=None, stage=None)
def test_class_batch_dict_needs_stage():
    with pytest.raises(ValueError, match="stage"):
        _make_model()(_two_views())


def test_class_batch_dict_stage_by_keyword_or_position():
    """OnlineProbe calls ``model(batch, stage)`` positionally."""
    torch.manual_seed(2)
    model_a = _make_model()
    model_b = copy.deepcopy(model_a)
    batch = _two_views()
    torch.manual_seed(7)
    out_a = model_a(batch, stage="fit")
    torch.manual_seed(7)
    out_b = model_b(batch, "fit")
    torch.testing.assert_close(out_a["loss"], out_b["loss"])
    torch.testing.assert_close(out_a["embedding"], out_b["embedding"])


def test_class_default_optimizer_is_adamw():
    """The class keeps the PR's default recipe: AdamW(lr=1e-3, wd=1e-4)."""
    assert _make_model().optim == {
        "optimizer": {"type": "AdamW", "lr": 1e-3, "weight_decay": 1e-4}
    }


def test_class_single_view_returns_embedding_and_no_loss():
    model = _make_model().eval()
    queue = model.callbacks_modules["densecl_global_queue"]
    out = model(torch.randn(B, 3, 16, 16))
    assert out.loss is None
    assert out.embedding.shape == (B, model.embed_dim) == (B, K)
    assert "projection" not in out
    assert int(queue.pointer) == 0


def test_class_tensor_path_matches_forward_function():
    """The tensor path computes the same step as ``spt.forward.densecl``."""
    torch.manual_seed(1)
    model_a = _make_model()
    model_b = copy.deepcopy(model_a)
    model_b.log = lambda *args, **kwargs: None
    for _ in range(3):  # covers the in-batch first step and the queue path
        batch = _two_views()
        v1, v2 = (view["image"] for view in batch["views"])
        torch.manual_seed(7)
        out_a = model_a(v1, v2)
        torch.manual_seed(7)
        out_b = model_b(batch, stage="fit")
        torch.testing.assert_close(out_a.loss, out_b["loss"])
        torch.testing.assert_close(out_a.embedding, out_b["embedding"])
    torch.testing.assert_close(model_a.state_dict(), model_b.state_dict())


def _official_densecl_loss(q, k, q_grid, k_grid, q_b, k_b, queue, queue2, lam):
    """Official DenseCL loss (WXinlong/DenseCL ``DenseCL.forward_train``).

    ``q, k``: [N, C]; ``*_grid``: [N, C, S]; ``*_b``: backbone maps [N, Cb, S];
    ``queue``/``queue2``: L2-normalized keys [C, K].
    """
    q, k = F.normalize(q, dim=1), F.normalize(k, dim=1)
    q_grid, k_grid = F.normalize(q_grid, dim=1), F.normalize(k_grid, dim=1)
    q_b, k_b = F.normalize(q_b, dim=1), F.normalize(k_b, dim=1)
    l_pos = torch.einsum("nc,nc->n", q, k).unsqueeze(-1)
    l_neg = torch.einsum("nc,ck->nk", q, queue)
    densecl_sim_ind = torch.matmul(q_b.permute(0, 2, 1), k_b).max(dim=2)[1]
    indexed_k_grid = torch.gather(
        k_grid, 2, densecl_sim_ind.unsqueeze(1).expand(-1, k_grid.size(1), -1)
    )
    l_pos_dense = (q_grid * indexed_k_grid).sum(1).view(-1).unsqueeze(-1)
    q_grid = q_grid.permute(0, 2, 1).reshape(-1, q_grid.size(1))
    l_neg_dense = torch.einsum("nc,ck->nk", q_grid, queue2)

    def head(pos, neg):
        logits = torch.cat([pos, neg], dim=1) / TEMP
        target = torch.zeros(logits.size(0), dtype=torch.long)
        return F.cross_entropy(logits, target)

    return (1 - lam) * head(l_pos, l_neg) + lam * head(l_pos_dense, l_neg_dense)


def test_class_matches_float64_official_loss():
    torch.manual_seed(0)
    # Train mode (the loss is computed only in training). The momentum update
    # is a no-op here (online == momentum weights) and the backbone has no
    # BatchNorm, so the key shuffle does not change the keys either.
    model = _make_model(queue_size=12).double().train()
    for name in ("densecl_global_queue", "densecl_dense_queue"):
        model.callbacks_modules[name].append(torch.randn(12, 16, dtype=torch.float64))
    # The queues as read by the loss, before this step's keys are enqueued.
    queue = F.normalize(model.callbacks_modules["densecl_global_queue"].get(), dim=1)
    queue2 = F.normalize(model.callbacks_modules["densecl_dense_queue"].get(), dim=1)
    v1 = torch.randn(B, 3, 16, 16, dtype=torch.float64)
    v2 = torch.randn(B, 3, 16, 16, dtype=torch.float64)
    out = model(v1, v2)
    (grad,) = torch.autograd.grad(out.loss, model.global_projector[0].weight)

    with torch.no_grad():
        k_b = [model.momentum_backbone(v2), model.momentum_backbone(v1)]
        k = [model.momentum_global_projector(m.mean(dim=(-2, -1))) for m in k_b]
        k_grid = [model.momentum_local_projector(m).flatten(2) for m in k_b]
    expected = 0
    for i, view in enumerate((v1, v2)):
        q_b = model.backbone(view)
        expected = expected + 0.5 * _official_densecl_loss(
            model.global_projector(q_b.mean(dim=(-2, -1))),
            k[i],
            model.local_projector(q_b).flatten(2),
            k_grid[i],
            q_b.flatten(2),
            k_b[i].flatten(2),
            queue.T,
            queue2.T,
            lam=0.5,
        )
    (expected_grad,) = torch.autograd.grad(expected, model.global_projector[0].weight)
    torch.testing.assert_close(out.loss, expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(grad, expected_grad, rtol=1e-10, atol=1e-12)


def test_class_builds_spatial_timm_resnet():
    model = DenseCL(
        "resnet18", projector_dims=(32, 16), queue_length=8, low_resolution=True
    ).train()
    out = model(torch.randn(2, 3, 32, 32), torch.randn(2, 3, 32, 32))
    assert model.embed_dim == 512
    assert out.embedding.shape == (4, 512) and torch.isfinite(out.loss)
    assert int(model.callbacks_modules["densecl_global_queue"].pointer) == 4
