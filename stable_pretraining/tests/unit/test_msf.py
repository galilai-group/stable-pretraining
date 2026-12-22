"""Unit tests for MSF (Mean Shift for Self-Supervised Learning)."""

import lightning as pl
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics.classification import MulticlassAccuracy

import stable_pretraining as spt
from stable_pretraining.backbone import TeacherStudentWrapper
from stable_pretraining.callbacks.queues import UnsortedQueue
from stable_pretraining.forward import msf
from stable_pretraining.losses import BYOLLoss, MSFLoss
from stable_pretraining.methods.msf import MSF

pytestmark = pytest.mark.unit

B = 4


def encoder():
    """A tiny encoder (8-d features) so the tests run fast on CPU."""
    return nn.Sequential(nn.Conv2d(3, 8, 8, 8), nn.AdaptiveAvgPool2d(1), nn.Flatten())


def make_model():
    return MSF(
        encoder_name=encoder(),
        projector_dims=(16, 4),
        predictor_hidden_dim=16,
        queue_length=32,
        topk=2,
    )


def two_view_batch(labels=True):
    """A training batch as ``MultiViewTransform`` yields it, after collation."""
    views = [
        {"image": torch.randn(B, 3, 32, 32)}
        | ({"label": torch.arange(B)} if labels else {})
        for _ in range(2)
    ]
    return {"views": views}


# --- MSFLoss -------------------------------------------------------------


def test_loss_matches_hand_computation():
    query = torch.tensor([[1.0, 0.0]])
    target = torch.tensor([[1.0, 0.0]])
    bank = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]])
    # 2 nearest neighbours of target: [1, 0] and [0.6, 0.8]
    # distances: 2 - 2 * 1 = 0 and 2 - 2 * 0.6 = 0.8, mean = 0.4
    loss = MSFLoss(topk=2)(query, target, bank)
    torch.testing.assert_close(loss, torch.tensor(0.4))


def test_loss_topk1_is_byol():
    torch.manual_seed(0)
    query, target = torch.randn(4, 8), torch.randn(4, 8)
    bank = torch.cat([target, torch.randn(10, 8)])
    torch.testing.assert_close(
        MSFLoss(topk=1)(query, target, bank), BYOLLoss()(query, target)
    )


def test_loss_topk_larger_than_bank_uses_whole_bank():
    query = torch.tensor([[1.0, 0.0]])
    target = torch.tensor([[1.0, 0.0]])
    bank = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    # both entries used: (0 + 2) / 2 = 1
    torch.testing.assert_close(MSFLoss(topk=5)(query, target, bank), torch.tensor(1.0))


@pytest.mark.parametrize("scale", [1e-6, 1e6])
def test_loss_and_grad_stay_finite_for_extreme_inputs(scale):
    torch.manual_seed(0)
    query = (torch.randn(4, 8) * scale).requires_grad_()
    target = torch.randn(4, 8) * scale
    bank = torch.cat([target, torch.randn(10, 8) * scale])
    loss = MSFLoss(topk=3)(query, target, bank)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(query.grad).all()


# --- MSF module, tensor interface --------------------------------------------


def test_queue_stores_only_target_view():
    model = make_model().train()
    view1, view2 = torch.randn(B, 3, 32, 32), torch.randn(B, 3, 32, 32)
    model(view1, view2)
    with torch.no_grad():
        target = model.projector.forward_teacher(model.backbone.forward_teacher(view2))
    torch.testing.assert_close(model.queue.get(), F.normalize(target, dim=-1))
    model(torch.randn(B, 3, 32, 32), torch.randn(B, 3, 32, 32))
    assert model.queue.get().shape == (2 * B, 4)


def test_only_student_gets_gradients():
    model = make_model().train()
    model(torch.randn(B, 3, 32, 32), torch.randn(B, 3, 32, 32)).loss.backward()
    assert all(p.grad is None for p in model.backbone.teacher.parameters())
    assert all(p.grad is None for p in model.projector.teacher.parameters())
    assert all(p.grad is not None for p in model.predictor.parameters())


def test_eval_returns_embedding_and_zero_loss():
    model = make_model().eval()
    with torch.no_grad():
        out = model(torch.randn(B, 3, 32, 32))
    assert out.loss.item() == 0
    assert out.embedding.shape == (B, model.embed_dim)
    assert out.projection is None


def _reference_loss(query, target, bank, k):
    """Official MSF code in float64: target in bank, k-NN of the target, mean."""
    query = F.normalize(query.double(), dim=-1)
    target = F.normalize(target.double(), dim=-1)
    bank = F.normalize(bank.double(), dim=-1)
    nn_index = (2 - 2 * target @ bank.T).topk(k, dim=1, largest=False).indices
    dist_q = 2 - 2 * query @ bank.T
    return (torch.gather(dist_q, 1, nn_index).sum(1) / k).mean()


def test_tensor_loss_matches_reference():
    model = make_model().train()
    view1, view2 = torch.randn(B, 3, 32, 32), torch.randn(B, 3, 32, 32)
    model(torch.randn(B, 3, 32, 32), torch.randn(B, 3, 32, 32))  # fill the bank
    out = model(view1, view2)
    with torch.no_grad():
        target = model.projector.forward_teacher(model.backbone.forward_teacher(view2))
        projection = model.projector.forward_student(
            model.backbone.forward_student(view1)
        )
        query = model.predictor(projection)
    bank = model.queue.get()
    assert bank.shape == (2 * B, 4)
    ref = _reference_loss(query, target, bank, k=2)
    torch.testing.assert_close(out.loss.double(), ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out.projection, projection)
    assert out.embedding.shape == (2 * B, model.embed_dim)


def test_eval_two_views_gives_loss_without_touching_bank():
    model = make_model().train()
    model(torch.randn(B, 3, 32, 32), torch.randn(B, 3, 32, 32))
    bank = model.queue.get().clone()
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(B, 3, 32, 32), torch.randn(B, 3, 32, 32))
    assert out.loss.item() > 0 and out.projection.shape == (B, 4)
    torch.testing.assert_close(model.queue.get(), bank)


def test_batch_dict_needs_stage():
    with pytest.raises(ValueError, match="stage"):
        make_model().train()(two_view_batch())


def test_batch_dict_accepts_positional_stage():
    # OnlineProbe's forward wrapper calls ``fn(batch, stage)`` positionally.
    batch = two_view_batch()
    torch.manual_seed(0)
    by_keyword = make_model().train()(batch, stage="fit")["loss"]
    torch.manual_seed(0)
    positional = make_model().train()(batch, "fit")
    assert set(positional) >= {"loss", "embedding", "label"}
    torch.testing.assert_close(positional["loss"], by_keyword)


def test_train_output_fields():
    out = make_model().train()(torch.randn(B, 3, 32, 32), torch.randn(B, 3, 32, 32))
    assert out.embedding.shape == (2 * B, 8)
    assert out.projection.shape == (B, 4)
    assert not out.embedding.requires_grad and out.projection.requires_grad


def _official_reference_loss(q_raw, t_raw, queue, k):
    """Official MSF algorithm (UMBCvision/MSF ``MeanShift.forward``), float64.

    The target batch is enqueued first, then its ``k`` nearest neighbours in
    the bank are found and the query is regressed onto them.
    """
    q = q_raw / q_raw.norm(dim=1, keepdim=True)
    t = t_raw / t_raw.norm(dim=1, keepdim=True)
    targets = torch.cat([queue, t])
    dist_t = 2 - 2 * t @ targets.T
    dist_q = 2 - 2 * q @ targets.T
    nn_index = dist_t.topk(k, dim=1, largest=False).indices
    return (torch.gather(dist_q, 1, nn_index).sum(dim=1) / k).mean()


def test_class_matches_float64_reference_with_prefilled_bank():
    torch.manual_seed(0)
    model = make_model().train()
    old = F.normalize(torch.randn(10, 4), dim=-1)
    model.queue.append(old)
    view1, view2 = torch.randn(B, 3, 32, 32), torch.randn(B, 3, 32, 32)

    # Reference on the same networks (train-mode BN uses batch statistics)
    q_raw = model.predictor(
        model.projector.forward_student(model.backbone.forward_student(view1))
    )
    with torch.no_grad():
        t_raw = model.projector.forward_teacher(model.backbone.forward_teacher(view2))
    params = list(model.predictor.parameters())
    ref = _official_reference_loss(q_raw.double(), t_raw.double(), old.double(), k=2)
    ref_grads = torch.autograd.grad(ref, params)

    out = model(view1, view2)
    grads = torch.autograd.grad(out.loss, params)
    torch.testing.assert_close(out.loss.double(), ref, atol=1e-5, rtol=1e-5)
    for g, rg in zip(grads, ref_grads):
        torch.testing.assert_close(g, rg, atol=1e-5, rtol=1e-4)


# --- MSF module, batch dict interface (as Module.training_step calls it) ----


def test_batch_training_returns_loss_embedding_and_label():
    out = make_model().train()(two_view_batch(), stage="fit")
    assert out["loss"].ndim == 0 and torch.isfinite(out["loss"])
    # Both views are concatenated, as in BYOL
    assert out["embedding"].shape == (2 * B, 8)
    assert out["label"].tolist() == list(range(B)) * 2
    out["loss"].backward()


def test_batch_matches_tensor_interface():
    batch = two_view_batch()
    torch.manual_seed(0)
    from_batch = make_model().train()(batch, stage="fit")["loss"]
    torch.manual_seed(0)
    views = batch["views"]
    from_tensors = make_model().train()(views[0]["image"], views[1]["image"]).loss
    torch.testing.assert_close(from_batch, from_tensors)


def test_batch_without_labels_returns_no_label():
    out = make_model().train()(two_view_batch(labels=False), stage="fit")
    assert "label" not in out and "loss" in out


def test_batch_needs_exactly_two_views():
    batch = {"views": two_view_batch()["views"] * 2}
    with pytest.raises(ValueError, match="exactly 2 views"):
        make_model().train()(batch, stage="fit")


def test_batch_eval_single_image_returns_embedding_without_loss():
    batch = {"image": torch.randn(B, 3, 32, 32), "label": torch.arange(B)}
    with torch.no_grad():
        out = make_model().eval()(batch, stage="validate")
    assert "loss" not in out
    assert out["embedding"].shape == (B, 8) and out["label"].tolist() == [0, 1, 2, 3]


# --- forward function and exports -------------------------------------------


def test_forward_function_with_spt_module():
    module = spt.Module(
        forward=msf,
        backbone=TeacherStudentWrapper(encoder()),
        projector=TeacherStudentWrapper(nn.Linear(8, 4)),
        predictor=nn.Linear(4, 4),
        queue=UnsortedQueue(max_length=32, shape=(4,)),
        msf_loss=MSFLoss(topk=2),
        optim={"optimizer": {"type": "SGD", "lr": 0.1}},
    ).train()
    out = module(two_view_batch(), stage="fit")
    assert torch.isfinite(out["loss"])
    assert module.queue.get().shape == (B, 4)


def test_is_exported():
    assert spt.MSF is MSF
    assert "MSF" in spt.__all__
    assert spt.losses.MSFLoss is MSFLoss


# --- training through spt.Manager and checkpoint resume ---------------------


@pytest.fixture
def manager_runtime(monkeypatch, tmp_path):
    """Run spt.Manager on CPU in a temp dir with only the registry callback."""
    from stable_pretraining._config import get_config
    from stable_pretraining.callbacks.factories import _DEFAULT_CALLBACK_REGISTRY

    config = get_config()
    monkeypatch.setattr(
        config,
        "_default_callbacks",
        {name: name == "registry" for name in _DEFAULT_CALLBACK_REGISTRY},
    )
    monkeypatch.setattr(config, "_requeue_checkpoint", False)
    monkeypatch.chdir(tmp_path)


def _manager_fit(model, max_steps, ckpt_path=None):
    trainer = pl.Trainer(
        accelerator="cpu",
        max_steps=max_steps,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )
    # batch_size=None yields each prepared dict unchanged
    batches = torch.utils.data.DataLoader(
        [two_view_batch() for _ in range(3)], batch_size=None
    )
    spt.Manager(
        trainer=trainer,
        module=model,
        data=spt.data.DataModule(train=batches),
        seed=0,
        ckpt_path=ckpt_path,
        weights_only=False,
    )()
    return trainer


def _teacher(model):
    return {
        k: v.detach().clone() for k, v in model.named_parameters() if ".teacher." in k
    }


def test_manager_fit_and_resume_keeps_ema_teacher(manager_runtime, tmp_path):
    model = make_model()
    model.optim = {"optimizer": {"type": "SGD", "lr": 0.1}}
    before = _teacher(model)
    trainer = _manager_fit(model, max_steps=2)
    assert trainer.global_step == 2
    assert any(
        isinstance(cb, spt.callbacks.TeacherStudentCallback) for cb in trainer.callbacks
    )
    trained = _teacher(model)
    # The EMA update moved the teacher away from its initial weights
    assert any(not torch.equal(before[k], trained[k]) for k in trained)

    ckpt = tmp_path / "msf.ckpt"
    trainer.save_checkpoint(ckpt)

    # A fresh model has a different random teacher until the checkpoint is loaded
    resumed = make_model()
    resumed.optim = model.optim
    trainer = _manager_fit(resumed, max_steps=2, ckpt_path=ckpt)
    assert trainer.global_step == 2
    restored = _teacher(resumed)
    for k in trained:
        torch.testing.assert_close(restored[k], trained[k])
    torch.testing.assert_close(resumed.queue.get(), model.queue.get())


def test_online_probe_fit_with_positional_stage(manager_runtime):
    model = make_model()
    model.optim = {"optimizer": {"type": "SGD", "lr": 0.1}}
    probe = spt.callbacks.OnlineProbe(
        model,
        name="linear_probe",
        input="embedding",
        target="label",
        probe=nn.Linear(8, B),
        loss=nn.CrossEntropyLoss(),
        metrics={"accuracy": MulticlassAccuracy(B)},
        verbose=False,
    )
    trainer = pl.Trainer(
        accelerator="cpu",
        max_steps=2,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        callbacks=[probe],
    )
    batches = torch.utils.data.DataLoader(
        [two_view_batch() for _ in range(2)], batch_size=None
    )
    spt.Manager(
        trainer=trainer,
        module=model,
        data=spt.data.DataModule(train=batches),
        seed=0,
    )()
    assert trainer.global_step == 2
    assert "train/linear_probe_loss_step" in trainer.callback_metrics
