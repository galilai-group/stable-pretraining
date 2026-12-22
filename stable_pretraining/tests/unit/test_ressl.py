"""Unit tests for ReSSL loss, EMA wrapper, queue, and distributed keys."""

import copy

import lightning as pl
from torch.utils.data import DataLoader

import pytest
import torch
import torchmetrics
from torch import nn
from torch.nn import functional as F
from unittest.mock import Mock

import stable_pretraining as spt
from stable_pretraining.backbone.ressl import ReSSLTeacherStudentWrapper
from stable_pretraining.callbacks.queues import UnsortedQueue
from stable_pretraining.losses import ReSSLLoss
from stable_pretraining.methods import ReSSL

pytestmark = pytest.mark.unit


def test_ressl_loss_is_finite_and_differentiable():
    torch.manual_seed(0)
    loss_fn = ReSSLLoss(temperature_student=0.1, temperature_teacher=0.04)
    student = F.normalize(torch.randn(4, 8), dim=-1).detach().requires_grad_()
    teacher = F.normalize(torch.randn(4, 8), dim=-1)
    queue = F.normalize(torch.randn(16, 8), dim=-1)

    loss = loss_fn(student, teacher, queue)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    loss.backward()
    assert student.grad is not None
    assert torch.isfinite(student.grad).all()
    assert teacher.grad is None


def test_ressl_loss_and_gradients_are_finite_for_extreme_logits():
    loss_fn = ReSSLLoss(temperature_student=1e-4, temperature_teacher=1e-4)
    student = torch.tensor([[1.0, 0.0], [-1.0, 0.0]], requires_grad=True)
    teacher = torch.tensor([[-1.0, 0.0], [1.0, 0.0]])
    queue = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])

    loss = loss_fn(student, teacher, queue)

    assert loss.ndim == 0
    assert torch.isfinite(loss)

    loss.backward()

    assert student.grad is not None
    assert torch.isfinite(student.grad).all()
    assert (student.grad.abs().sum(dim=1) > 0).all()


def test_ressl_loss_matches_manual_relational_cross_entropy():
    student = F.normalize(torch.tensor([[1.0, 2.0], [2.0, 1.0]]), dim=-1)
    teacher = F.normalize(torch.tensor([[2.0, 1.0], [1.0, 2.0]]), dim=-1)
    queue = F.normalize(torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]), dim=-1)
    loss_fn = ReSSLLoss(temperature_student=0.1, temperature_teacher=0.04)

    targets = (teacher @ queue.T / 0.04).softmax(dim=-1)
    log_probs = (student @ queue.T / 0.1).log_softmax(dim=-1)
    expected = -(targets * log_probs).sum(dim=-1).mean()
    torch.testing.assert_close(loss_fn(student, teacher, queue), expected)


def test_ressl_teacher_starts_equal_to_student():
    wrapper = ReSSLTeacherStudentWrapper(
        nn.Linear(4, 3),
        warm_init=True,
        base_ema_coefficient=0.9,
        final_ema_coefficient=0.9,
    )
    for student, teacher in zip(
        wrapper.student.parameters(), wrapper.teacher.parameters()
    ):
        torch.testing.assert_close(student, teacher)


def test_ressl_parameter_only_ema_does_not_copy_batchnorm_buffers():
    wrapper = ReSSLTeacherStudentWrapper(
        nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4)),
        warm_init=True,
        base_ema_coefficient=0.9,
        final_ema_coefficient=0.9,
    )
    with torch.no_grad():
        for param in wrapper.student.parameters():
            param.fill_(1.0)
        for param in wrapper.teacher.parameters():
            param.zero_()
        wrapper.teacher[1].running_mean.fill_(7.0)
        wrapper.student[1].running_mean.fill_(3.0)

    # Assumes update_teacher() uses the configured coefficient when called.
    wrapper.update_teacher()
    for param in wrapper.teacher.parameters():
        torch.testing.assert_close(param, torch.full_like(param, 0.1))
    torch.testing.assert_close(wrapper.teacher[1].running_mean, torch.full((4,), 7.0))


def _tiny_encoder():
    return nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.BatchNorm2d(8),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
    )


def _tiny_ressl(**kwargs):
    kwargs.setdefault("projector_dims", (16, 8))
    kwargs.setdefault("queue_length", 16)
    return ReSSL(encoder_name=_tiny_encoder(), **kwargs)


def test_ressl_standalone_forward():
    torch.manual_seed(0)
    model = _tiny_ressl()
    model.train()
    weak = torch.randn(4, 3, 4, 4)
    strong = torch.randn(4, 3, 4, 4)
    queue_before = model.queue.get().clone()

    out = model(weak, strong)
    assert out.loss.ndim == 0 and torch.isfinite(out.loss)
    assert out.embedding.shape == (4, 8) and not out.embedding.requires_grad
    torch.testing.assert_close(out.projection.norm(dim=-1), torch.ones(4))
    out.loss.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.backbone.student.parameters()
    )
    assert all(p.grad is None for p in model.backbone.teacher.parameters())
    # The four new teacher keys were enqueued after the loss was computed.
    assert not torch.equal(model.queue.get(), queue_before)
    assert int(model.queue.pointer) == 4

    model.eval()
    queue_before = model.queue.get().clone()
    with torch.no_grad():
        out = model(weak)
    assert out.loss.item() == 0.0 and out.projection is None
    assert out.embedding.shape == (4, 8)
    torch.testing.assert_close(model.queue.get(), queue_before)


def test_ressl_class_accepts_batch_dict_with_keyword_or_positional_stage():
    torch.manual_seed(0)
    model = _tiny_ressl()
    model.train()
    model.log = Mock()
    batch = {
        "views": [
            {"image": torch.randn(4, 3, 4, 4)},
            {"image": torch.randn(4, 3, 4, 4)},
        ]
    }
    for output in (model(batch, stage="fit"), model(batch, "fit")):
        assert isinstance(output, dict)
        assert output["loss"].ndim == 0 and torch.isfinite(output["loss"])
        assert output["embedding"].shape == (4, 8)
    output["loss"].backward()
    assert any(p.grad is not None for p in model.backbone.student.parameters())
    with pytest.raises(ValueError, match="stage"):
        model(batch)


def test_ressl_class_loss_matches_forward_function_and_reference():
    """Tensor path, dict path and a float64 reference of Eqs. 3-5 agree."""
    torch.manual_seed(0)
    model = _tiny_ressl(temperature_student=0.1, temperature_teacher=0.04)
    model.train()
    model.log = Mock()
    twin = copy.deepcopy(model)
    weak = torch.randn(4, 3, 4, 4)
    strong = torch.randn(4, 3, 4, 4)
    queue = model.queue.get().clone().double()

    with torch.no_grad():
        z_t = F.normalize(model.projector.teacher(model.backbone.teacher(weak)), dim=-1)
        z_s = F.normalize(
            model.projector.student(model.backbone.student(strong)), dim=-1
        )
    p_t = torch.softmax(z_t.double() @ queue.T / 0.04, dim=-1)
    log_p_s = torch.log_softmax(z_s.double() @ queue.T / 0.1, dim=-1)
    expected = -(p_t * log_p_s).sum(dim=-1).mean()

    tensor_loss = model(weak, strong).loss
    dict_loss = twin({"views": [{"image": weak}, {"image": strong}]}, "fit")["loss"]
    torch.testing.assert_close(tensor_loss.double(), expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(dict_loss, tensor_loss)
    torch.testing.assert_close(model.queue.get(), twin.queue.get())


def test_ressl_tensor_api_matches_float64_reference():
    """The class's tensor path equals Eq. 3-5 of the paper (loss and grads)."""
    torch.manual_seed(0)
    model = ReSSL(
        encoder_name=_tiny_encoder(),
        projector_dims=(16, 8),
        queue_length=12,
        temperature_teacher=0.04,
        temperature_student=0.1,
    ).double()
    model.train()
    weak = torch.randn(6, 3, 2, 2, dtype=torch.float64)
    strong = torch.randn(6, 3, 2, 2, dtype=torch.float64)

    # Independent reference on deep copies (BatchNorm is permutation-invariant,
    # so the teacher batch shuffle does not change the result).
    ref = copy.deepcopy(model)
    queue = ref.queue.get().clone()
    z2 = F.normalize(ref.projector.student(ref.backbone.student(strong)), dim=-1)
    with torch.no_grad():
        z1 = F.normalize(ref.projector.teacher(ref.backbone.teacher(weak)), dim=-1)
    p1 = torch.exp(z1 @ queue.T / 0.04)
    p1 = p1 / p1.sum(dim=1, keepdim=True)
    logits2 = z2 @ queue.T / 0.1
    log_p2 = logits2 - torch.log(torch.exp(logits2).sum(dim=1, keepdim=True))
    expected = -(p1 * log_p2).sum(dim=1).mean()
    expected.backward()

    output = model(weak, strong)
    output.loss.backward()
    torch.testing.assert_close(output.loss, expected, rtol=1e-12, atol=1e-12)
    for (name, p), p_ref in zip(
        model.named_parameters(), ref.parameters(), strict=True
    ):
        if p_ref.grad is None:
            assert p.grad is None, name
        else:
            torch.testing.assert_close(p.grad, p_ref.grad, rtol=1e-10, atol=1e-12)
    assert output.embedding.shape == (6, 8)
    assert output.projection.shape == (6, 8)
    # The training step pushes the teacher keys into the queue.
    torch.testing.assert_close(model.queue.out[:6], z1)

    # Eval contract: embedding only, zero loss, queue untouched.
    model.eval()
    before = model.queue.out.clone()
    out = model(weak)
    assert out.loss.item() == 0.0 and out.projection is None
    with torch.no_grad():
        torch.testing.assert_close(out.embedding, model.backbone.student(weak))
    model(weak, strong)
    torch.testing.assert_close(model.queue.out, before)


def test_ressl_manager_checkpoint_resume(tmp_path):
    def make_model():
        return spt.ReSSL(
            encoder_name=_tiny_encoder(),
            projector_dims=(16, 8),
            queue_length=11,
            ema_decay_start=0.9,
            ema_decay_end=0.9,
        )

    images = torch.randn(8, 3, 4, 4, generator=torch.Generator().manual_seed(0))

    def make_data():
        samples = [
            {"views": [{"image": image + 2.0}, {"image": image - 2.0}]}
            for image in images
        ]
        return spt.data.DataModule(train=DataLoader(samples, batch_size=4))

    def make_trainer(max_epochs, callbacks=()):
        return pl.Trainer(
            accelerator="cpu",
            devices=1,
            max_epochs=max_epochs,
            callbacks=list(callbacks),
            default_root_dir=tmp_path,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )

    def snapshot(model):
        prefixes = ("backbone.teacher.", "projector.teacher.", "queue.")
        return {
            name: value.detach().clone()
            for name, value in model.state_dict().items()
            if name.startswith(prefixes)
        }

    model = make_model()
    initial = snapshot(model)
    trainer = make_trainer(max_epochs=1)
    manager = spt.Manager(trainer=trainer, module=model, data=make_data(), seed=0)
    manager()
    assert trainer.global_step == 2

    trained = snapshot(model)
    assert not torch.equal(
        trained["backbone.teacher.0.weight"], initial["backbone.teacher.0.weight"]
    )
    assert trained["backbone.teacher.1.num_batches_tracked"].item() == 2
    assert trained["queue.pointer"].item() == 8

    checkpoint = tmp_path / "ressl.ckpt"
    manager.save_checkpoint(str(checkpoint))

    class CheckRestoredState(pl.Callback):
        checked = False

        def on_train_start(self, trainer, pl_module):
            assert trainer.global_step == 2
            torch.testing.assert_close(snapshot(pl_module), trained, rtol=0, atol=0)
            self.checked = True

    check = CheckRestoredState()
    resumed_trainer = make_trainer(max_epochs=2, callbacks=[check])
    spt.Manager(
        trainer=resumed_trainer,
        module=make_model(),
        data=make_data(),
        seed=0,
        ckpt_path=str(checkpoint),
        weights_only=False,
    )()

    assert check.checked
    assert resumed_trainer.global_step == 4


def test_ressl_trains_with_online_probe(tmp_path):
    """OnlineProbe calls the class forward as fn(batch, stage), positionally."""
    torch.manual_seed(0)
    model = _tiny_ressl()
    samples = [
        {
            "views": [
                {"image": torch.randn(3, 4, 4), "label": torch.tensor(i % 2)},
                {"image": torch.randn(3, 4, 4), "label": torch.tensor(i % 2)},
            ]
        }
        for i in range(8)
    ]
    probe = spt.callbacks.OnlineProbe(
        model,
        name="linear_probe",
        input="embedding",
        target="label",
        probe=nn.Linear(8, 2),
        loss=nn.CrossEntropyLoss(),
        metrics={"top1": torchmetrics.classification.MulticlassAccuracy(2)},
    )
    trainer = pl.Trainer(
        accelerator="cpu",
        max_steps=2,
        callbacks=[probe, spt.callbacks.TeacherStudentCallback()],
        default_root_dir=tmp_path,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(model, train_dataloaders=DataLoader(samples, batch_size=4))
    assert trainer.global_step == 2
    assert "linear_probe" in model.callbacks_modules


def test_ressl_queue_append_and_state_dict_roundtrip():
    queue = UnsortedQueue(max_length=8, shape=4)
    initial = F.normalize(torch.randn(8, 4), dim=-1)
    queue.append(initial)
    before = queue.get().detach().clone()
    keys = F.normalize(torch.randn(2, 4), dim=-1)
    queue.append(keys)
    assert queue.get().shape == (8, 4)
    assert not torch.equal(queue.get(), before)

    restored = UnsortedQueue(max_length=8, shape=4)
    restored.load_state_dict(copy.deepcopy(queue.state_dict()))
    torch.testing.assert_close(restored.get(), queue.get())
    for key, value in queue.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[key], value)


def test_ressl_loss_does_not_backprop_to_queue():
    loss_fn = ReSSLLoss()

    student = F.normalize(torch.randn(4, 8), dim=-1).detach().requires_grad_()

    teacher = F.normalize(torch.randn(4, 8), dim=-1)

    queue = F.normalize(torch.randn(16, 8), dim=-1).detach().requires_grad_()

    loss = loss_fn(student, teacher, queue)
    loss.backward()

    assert student.grad is not None
    assert queue.grad is None
