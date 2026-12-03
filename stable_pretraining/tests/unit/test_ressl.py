"""Unit tests for ReSSL loss, EMA wrapper, queue, and distributed keys."""

import copy
import os
import tempfile

import lightning as pl
from torch.utils.data import DataLoader

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn import functional as F
from unittest.mock import Mock

import stable_pretraining as spt
from stable_pretraining.backbone.ressl import ReSSLTeacherStudentWrapper
from stable_pretraining.callbacks.queues import UnsortedQueue
from stable_pretraining.losses import ReSSLLoss
from stable_pretraining.methods import ReSSL
from stable_pretraining.utils import all_gather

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


def test_ressl_standalone_forward():
    class TinyEncoder(nn.Module):
        num_features = 8

        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Flatten(),
                nn.Linear(4, 8),
            )

        def forward(self, x):
            return self.net(x)

    model = ReSSL(
        encoder_name=TinyEncoder(),
        queue_size=16,
    )
    model.train()

    weak = torch.randn(4, 1, 2, 2)
    strong = torch.randn(4, 1, 2, 2)

    batch = {"views": [{"image": weak}, {"image": strong}]}

    model.log = Mock()
    output = model(batch, stage="fit")

    assert isinstance(output, dict)
    loss = output["loss"]
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None for p in model.backbone.student.parameters())


def test_ressl_manager_checkpoint_resume(tmp_path):
    def make_model():
        return spt.ReSSL(
            encoder_name=nn.Sequential(
                nn.Flatten(),
                nn.Linear(4, 8),
                nn.BatchNorm1d(8),
            ),
            encoder_dim=8,
            queue_size=11,
            ema_decay_start=0.9,
            ema_decay_end=0.9,
        )

    images = torch.randn(8, 1, 2, 2, generator=torch.Generator().manual_seed(0))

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
        prefixes = ("backbone.teacher.", "projection_head.teacher.", "queue.")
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
        trained["backbone.teacher.1.weight"], initial["backbone.teacher.1.weight"]
    )
    assert trained["backbone.teacher.2.num_batches_tracked"].item() == 2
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


def _distributed_queue_worker(rank: int, init_file: str) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
    )
    try:
        local = torch.tensor([[float(rank + 1), float(rank + 2)]])
        gathered = torch.cat(all_gather(local), dim=0)
        expected = torch.tensor([[1.0, 2.0], [2.0, 3.0]])
        torch.testing.assert_close(gathered, expected)

        queue = UnsortedQueue(max_length=4, shape=2)
        queue.append(torch.zeros(4, 2))
        queue.append(gathered)
        contents = queue.get().detach().clone()
        other = contents.clone()
        dist.broadcast(other, src=0)
        torch.testing.assert_close(contents, other)

        pointer = queue.state_dict()["pointer"].clone()
        reference_pointer = pointer.clone()
        dist.broadcast(reference_pointer, src=0)
        torch.testing.assert_close(pointer, reference_pointer)
    finally:
        dist.destroy_process_group()


def test_ressl_loss_does_not_backprop_to_queue():
    loss_fn = ReSSLLoss()

    student = F.normalize(torch.randn(4, 8), dim=-1).detach().requires_grad_()

    teacher = F.normalize(torch.randn(4, 8), dim=-1)

    queue = F.normalize(torch.randn(16, 8), dim=-1).detach().requires_grad_()

    loss = loss_fn(student, teacher, queue)
    loss.backward()

    assert student.grad is not None
    assert queue.grad is None


@pytest.mark.skipif(
    not dist.is_available() or os.name == "nt",
    reason="Requires torch.distributed and POSIX file init",
)
def test_ressl_ddp_gather_and_synchronized_queue():
    # Use spawn, not fork, to match distributed test isolation.
    with tempfile.TemporaryDirectory() as tmpdir:
        init_file = os.path.join(tmpdir, "dist_init")
        mp.spawn(_distributed_queue_worker, args=(init_file,), nprocs=2, join=True)
