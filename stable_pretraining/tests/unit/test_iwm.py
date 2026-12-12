"""Unit tests for IWM-specific behavior."""

from copy import deepcopy

import lightning as pl
import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import stable_pretraining as spt
from stable_pretraining.methods.iwm import IWM

pytestmark = pytest.mark.unit

B, ACTION_DIM = 2, 7


def _tiny_vit(img_size: int = 64):
    import timm

    return timm.create_model(
        "vit_tiny_patch16_224",
        num_classes=0,
        pretrained=False,
        img_size=img_size,
    )


def _model(seed: int = 0, **kwargs):
    torch.manual_seed(seed)
    return IWM(
        model_or_model_name=_tiny_vit(),
        predictor_embed_dim=32,
        predictor_depth=1,
        action_dim=ACTION_DIM,
        num_targets=2,
        **kwargs,
    ).train()


def _inputs(seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randn(B, 3, 64, 64, generator=g),
        torch.randn(B, 3, 64, 64, generator=g),
        torch.randn(B, ACTION_DIM, generator=g),
    )


def _forward(model, source, target, action, mask_seed: int = 0):
    """Run a training forward with a fixed mask, so outputs are comparable."""
    torch.manual_seed(mask_seed)
    batch = {"source": {"image": source}, "target": {"image": target}, "action": action}
    return model(batch, stage="fit")


def test_iwm_context_is_every_patch_outside_the_masked_blocks():
    model = _model()
    patches = torch.randn(B, 16, 192)

    mask_out = model.masking(patches, grid_h=4, grid_w=4)
    context = set(mask_out.context_idx[0].tolist())
    masked = set(mask_out.target_idx[0].tolist())

    assert masked
    assert context.isdisjoint(masked)
    assert context | masked == set(range(16))


def test_iwm_loss_is_mse_to_layer_normed_targets():
    model = _model()
    output = _forward(model, *_inputs())

    assert output["predictions"].shape == output["targets"].shape
    assert torch.allclose(
        output["loss"], F.mse_loss(output["predictions"], output["targets"])
    )
    assert torch.allclose(
        output["targets"].mean(-1),
        torch.zeros_like(output["targets"][..., 0]),
        atol=1e-5,
    )


def test_iwm_targets_come_from_the_target_view():
    model = _model()
    source, target, action = _inputs()
    other_source, other_target, _ = _inputs(seed=1)

    base = _forward(model, source, target, action)
    new_target = _forward(model, source, other_target, action)
    new_source = _forward(model, other_source, target, action)

    # The teacher only sees the target; the student and predictor only the source
    assert not torch.allclose(base["targets"], new_target["targets"])
    assert torch.allclose(base["predictions"], new_target["predictions"])
    assert torch.allclose(base["targets"], new_source["targets"])
    assert not torch.allclose(base["predictions"], new_source["predictions"])


def test_iwm_predictions_are_conditioned_on_the_action():
    model = _model()
    source, target, action = _inputs()

    output = _forward(model, source, target, action)
    zero_action = _forward(model, source, target, torch.zeros_like(action))
    assert not torch.allclose(output["predictions"], zero_action["predictions"])

    output["loss"].backward()
    action_mlp_grads = [p.grad for p in model.predictor.query_cond_net.parameters()]
    assert all(g is not None and g.abs().sum() > 0 for g in action_mlp_grads)


def test_iwm_targets_do_not_depend_on_the_student():
    model = _model()
    base = _forward(model, *_inputs())
    assert not base["targets"].requires_grad

    with torch.no_grad():
        for p in model.encoder.student.parameters():
            p.add_(0.1)
    perturbed = _forward(model, *_inputs())

    assert torch.allclose(base["targets"], perturbed["targets"])
    assert not torch.allclose(base["predictions"], perturbed["predictions"])


def test_iwm_embedding_encodes_the_target_view():
    model = _model()
    source, target, action = _inputs()
    other_source, _, _ = _inputs(seed=1)

    base = _forward(model, source, target, action)
    new_source = _forward(model, other_source, target, action)

    assert base["embedding"].shape == (B, 192)
    assert torch.allclose(base["embedding"], new_source["embedding"])


def test_iwm_eval_returns_student_embedding_without_prediction():
    model = _model().eval()
    batch = {"image": torch.randn(B, 3, 64, 64)}

    with torch.no_grad():
        output = model(batch, stage="validate")
        for p in model.encoder.teacher.parameters():
            p.add_(0.1)
        after_teacher_change = model(batch, stage="validate")

    assert output.keys() == {"embedding"}
    assert output["embedding"].shape == (B, 192)
    assert torch.allclose(output["embedding"], after_teacher_change["embedding"])


def _manager_data():
    g = torch.Generator().manual_seed(0)
    samples = [
        {
            "source": {"image": torch.randn(3, 64, 64, generator=g)},
            "target": {"image": torch.randn(3, 64, 64, generator=g)},
            "action": torch.randn(ACTION_DIM, generator=g),
        }
        for _ in range(16)
    ]
    return spt.data.DataModule(train=DataLoader(samples, batch_size=4, drop_last=True))


def _trainable_model(seed: int, ema_decay_start: float):
    model = _model(seed=seed, ema_decay_start=ema_decay_start)
    model.optim = {"optimizer": {"type": "AdamW", "lr": 1e-3}}
    return model


def _trainer(max_steps: int, *callbacks):
    return pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_steps=max_steps,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        callbacks=[spt.callbacks.TeacherStudentCallback(), *callbacks],
    )


class _CaptureOnTrainStart(pl.Callback):
    """Snapshot the training state right after the checkpoint is restored."""

    def on_train_start(self, trainer, pl_module):
        self.global_step = trainer.global_step
        self.teacher = deepcopy(pl_module.encoder.teacher.state_dict())
        self.ema_coefficient = pl_module.encoder.ema_coefficient.clone()
        self.optimizer = deepcopy(trainer.optimizers[0].state_dict()["state"])


def test_iwm_trains_and_resumes_through_manager(tmp_path):
    # --- train a few steps and save a checkpoint --------------------------
    model = _trainable_model(seed=0, ema_decay_start=0.9)
    initial_teacher = deepcopy(model.encoder.teacher.state_dict())
    trainer = _trainer(3)
    spt.Manager(trainer=trainer, module=model, data=_manager_data(), seed=0)()

    assert trainer.global_step == 3
    assert torch.isfinite(trainer.callback_metrics["fit/loss"])

    saved_teacher = deepcopy(model.encoder.teacher.state_dict())
    student = model.encoder.student.state_dict()
    # The EMA moved the teacher, and it lags the student rather than copying it
    assert any(not torch.equal(v, initial_teacher[k]) for k, v in saved_teacher.items())
    assert any(not torch.equal(v, student[k]) for k, v in saved_teacher.items())
    saved_ema_coefficient = model.encoder.ema_coefficient.clone()
    saved_optimizer = deepcopy(trainer.optimizers[0].state_dict()["state"])
    ckpt = tmp_path / "iwm.ckpt"
    trainer.save_checkpoint(ckpt)

    # --- resume into a freshly initialized model ---------------------------
    # Different seed and EMA schedule, so anything not restored would show
    resumed = _trainable_model(seed=1, ema_decay_start=0.5)
    fresh_teacher = resumed.encoder.teacher.state_dict()
    assert any(not torch.equal(v, saved_teacher[k]) for k, v in fresh_teacher.items())

    capture = _CaptureOnTrainStart()
    resumed_trainer = _trainer(5, capture)
    spt.Manager(
        trainer=resumed_trainer,
        module=resumed,
        data=_manager_data(),
        seed=0,
        ckpt_path=str(ckpt),
        weights_only=False,
    )()

    # The teacher, EMA coefficient and optimizer state came back exactly as saved
    assert capture.global_step == 3
    torch.testing.assert_close(capture.teacher, saved_teacher, rtol=0, atol=0)
    torch.testing.assert_close(
        capture.ema_coefficient, saved_ema_coefficient, rtol=0, atol=0
    )
    torch.testing.assert_close(capture.optimizer, saved_optimizer, rtol=0, atol=0)

    # Training continued from step 3 and kept updating the restored teacher
    assert resumed_trainer.global_step == 5
    assert torch.isfinite(resumed_trainer.callback_metrics["fit/loss"])
    teacher = resumed.encoder.teacher.state_dict()
    assert any(not torch.equal(v, saved_teacher[k]) for k, v in teacher.items())
