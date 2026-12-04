"""SimDINOv2 method-level tests: view ordering, forward function, Manager resume."""

import types
from unittest.mock import patch

import lightning as pl
import pytest
import timm.models
import torch
from timm.models.vision_transformer import VisionTransformer
from torch import nn

import stable_pretraining as spt
from stable_pretraining.forward import simdinov2 as simdinov2_forward
from stable_pretraining.losses import SimDINOv2Loss
from stable_pretraining.methods.simdinov2 import (
    SimDINOv2,
    _encode,
    _split_cls_patches,
)

pytestmark = pytest.mark.unit

B = 4
N_GLOBAL = 2
N_LOCAL = 3
WRAPPERS = ("backbone", "cls_head", "patch_head")


def _vit(**kwargs):
    return VisionTransformer(
        img_size=32,
        patch_size=8,
        embed_dim=24,
        depth=2,
        num_heads=3,
        num_classes=0,
        dynamic_img_size=True,
        **kwargs,
    )


def _model(**vit_kwargs):
    return SimDINOv2(
        encoder_name=_vit(**vit_kwargs),
        projector_hidden_dim=16,
        projector_bottleneck_dim=8,
        image_size=32,
    )


def _views(seed=0):
    g = torch.Generator().manual_seed(seed)
    global_views = [torch.randn(B, 3, 32, 32, generator=g) for _ in range(N_GLOBAL)]
    local_views = [torch.randn(B, 3, 16, 16, generator=g) for _ in range(N_LOCAL)]
    return global_views, local_views


class _RecordingLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.inner = SimDINOv2Loss()
        self.calls = []

    def forward(self, **kwargs):
        self.calls.append(kwargs)
        return self.inner(**kwargs)


def test_student_views_reach_the_loss_globals_first():
    """``student[:n_global]`` must be the global crops, then the locals follow.

    The coding rate and the ``no_diag`` exclusion both read the first
    ``n_teacher`` student views, which the paper (footnote 3) and upstream
    ``ssl_meta_arch_sim.py`` define as the global views.
    """
    model = _model()
    recorder = _RecordingLoss()
    model.loss_fn = recorder
    global_views, local_views = _views()

    model(global_views=global_views, local_views=local_views)

    student = recorder.calls[0]["student_cls_feats"]
    teacher = recorder.calls[0]["teacher_cls_feats"]
    assert student.shape[:2] == (N_GLOBAL + N_LOCAL, B)
    assert teacher.shape[:2] == (N_GLOBAL, B)

    with torch.no_grad():
        local_cls, _ = _split_cls_patches(
            _encode(model.backbone.student, torch.cat(local_views)), model._has_cls
        )
        expected_locals = model.cls_head.forward_student(local_cls)
    torch.testing.assert_close(
        student[N_GLOBAL:].detach(), expected_locals.view(N_LOCAL, B, -1)
    )


def test_patch_features_are_gathered_at_masked_positions_only():
    model = _model()
    recorder = _RecordingLoss()
    model.loss_fn = recorder
    model(global_views=_views()[0])

    call = recorder.calls[0]
    n_masked = int(call["patch_mask"].sum())
    assert n_masked > 0
    assert call["student_patch_feats"].shape == (n_masked, 8)
    assert call["teacher_patch_feats"].shape == (n_masked, 8)


@pytest.mark.parametrize(
    "vit_kwargs", [{"reg_tokens": 2}, {"class_token": False, "global_pool": "avg"}]
)
def test_prefix_tokens_are_excluded_from_patches(vit_kwargs):
    """Register tokens (or a missing CLS token) must not shift the patch layout."""
    model = _model(**vit_kwargs)
    recorder = _RecordingLoss()
    model.loss_fn = recorder
    global_views, local_views = _views()

    out = model(global_views=global_views, local_views=local_views)
    out.loss.backward()

    call = recorder.calls[0]
    assert call["patch_mask"].shape == (N_GLOBAL * B, 16)
    assert call["student_patch_feats"].shape[0] == int(call["patch_mask"].sum())
    assert torch.isfinite(out.loss)
    assert out.embedding.shape == (N_GLOBAL * B, 24)


def _module_from(model):
    """Wrap a SimDINOv2's components in ``spt.Module`` with the forward function."""
    return spt.Module(
        forward=simdinov2_forward,
        backbone=model.backbone,
        cls_head=model.cls_head,
        patch_head=model.patch_head,
        mask_token=model.mask_token,
        simdinov2_loss=SimDINOv2Loss(),
    )


def _batch(global_views, local_views, labels=None):
    batch = {}
    for i, view in enumerate(global_views):
        batch[f"global_{i}"] = {"image": view}
    for i, view in enumerate(local_views):
        batch[f"local_{i}"] = {"image": view}
    if labels is not None:
        for view in batch.values():
            view["label"] = labels
    return batch


@pytest.mark.filterwarnings("ignore:.*self.log.*")
@pytest.mark.filterwarnings("ignore:.*no module registered.*")
def test_forward_function_matches_method_class():
    model = _model()
    module = _module_from(model)
    global_views, local_views = _views()

    torch.manual_seed(123)
    expected = model(global_views=global_views, local_views=local_views)
    torch.manual_seed(123)
    out = module(_batch(global_views, local_views, torch.arange(B)), stage="fit")

    torch.testing.assert_close(out["loss"], expected.loss)
    torch.testing.assert_close(out["embedding"], expected.embedding)
    assert out["embedding"].shape == (N_GLOBAL * B, 24)
    assert out["label"].shape == (N_GLOBAL * B,)
    out["loss"].backward()
    assert model.mask_token.grad is not None


def test_forward_function_eval_paths_return_teacher_embedding_without_loss():
    module = _module_from(_model()).eval()
    images = torch.randn(B, 3, 32, 32)

    single = module({"image": images, "label": torch.arange(B)}, stage="validate")
    assert "loss" not in single
    assert single["embedding"].shape == (B, 24)
    assert not single["embedding"].requires_grad

    global_views, local_views = _views()
    multi = module(_batch(global_views, local_views), stage="validate")
    assert "loss" not in multi
    assert multi["embedding"].shape == (N_GLOBAL * B, 24)


def test_forward_function_requires_loss_attribute():
    model = _model()
    module = spt.Module(
        forward=simdinov2_forward,
        backbone=model.backbone,
        cls_head=model.cls_head,
        patch_head=model.patch_head,
        mask_token=model.mask_token,
    )
    with pytest.raises(ValueError, match="simdinov2_loss"):
        module(_batch(*_views()), stage="fit")


# --- Manager training + checkpoint resume -----------------------------------


class _MultiCropDataset(torch.utils.data.Dataset):
    def __len__(self):
        return 16

    def __getitem__(self, idx):
        g = torch.Generator().manual_seed(idx)
        label = torch.tensor(idx % 2)
        sample = {
            f"global_{i}": {"image": torch.randn(3, 32, 32, generator=g)}
            for i in range(N_GLOBAL)
        }
        sample.update(
            {
                f"local_{i}": {"image": torch.randn(3, 16, 16, generator=g)}
                for i in range(N_LOCAL)
            }
        )
        for view in sample.values():
            view["label"] = label
        return sample


def _method_forward(self, batch, stage):
    """Same ``(batch, stage)`` adapter the benchmarks bind onto method classes."""
    global_views = [v["image"] for k, v in batch.items() if k.startswith("global")]
    local_views = [v["image"] for k, v in batch.items() if k.startswith("local")]
    output = SimDINOv2.forward(self, global_views=global_views, local_views=local_views)
    self.log(f"{stage}/loss", output.loss, on_step=True)
    return {"loss": output.loss, "embedding": output.embedding}


def _build(entry):
    model = _model()
    if entry == "method":
        model.forward = types.MethodType(_method_forward, model)
        model.optim = {"optimizer": {"type": "AdamW", "lr": 1e-3}}
        return model
    module = _module_from(model)
    module.optim = {"optimizer": {"type": "AdamW", "lr": 1e-3}}
    return module


def _trainer(tmp_path, max_steps, callbacks=()):
    return pl.Trainer(
        max_steps=max_steps,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        default_root_dir=str(tmp_path),
        callbacks=[
            spt.callbacks.TeacherStudentCallback(
                update_frequency=1, update_after_backward=True
            ),
            *callbacks,
        ],
    )


def _data():
    return spt.data.DataModule(
        train=torch.utils.data.DataLoader(
            _MultiCropDataset(), batch_size=B, shuffle=False, drop_last=True
        )
    )


def _snapshot(wrapper):
    return {
        "student": {
            k: v.detach().clone() for k, v in wrapper.student.state_dict().items()
        },
        "teacher": {
            k: v.detach().clone() for k, v in wrapper.teacher.state_dict().items()
        },
        "ema": wrapper.ema_coefficient.detach().clone(),
    }


def _assert_state_equal(a, b):
    for key in a:
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)


class _CaptureOnTrainStart(pl.Callback):
    def __init__(self):
        self.snapshot = None
        self.global_step = None

    def on_train_start(self, trainer, pl_module):
        self.snapshot = {name: _snapshot(getattr(pl_module, name)) for name in WRAPPERS}
        self.global_step = trainer.global_step


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("entry", ["method", "forward_fn"])
def test_manager_trains_and_resume_restores_ema_teacher(entry, tmp_path):
    """Train through ``spt.Manager``, checkpoint, resume: the EMA teacher survives."""
    pl.seed_everything(0)
    first = _build(entry)
    trainer = _trainer(tmp_path / "first", max_steps=3)
    spt.Manager(trainer=trainer, module=first, data=_data(), seed=0)()
    assert trainer.global_step == 3

    saved = {name: _snapshot(getattr(first, name)) for name in WRAPPERS}
    # The teacher must have moved off the student, or the test proves nothing.
    backbone = saved["backbone"]
    assert any(
        not torch.equal(backbone["student"][k], backbone["teacher"][k])
        for k in backbone["student"]
        if backbone["student"][k].is_floating_point()
    )
    ckpt = tmp_path / "simdinov2.ckpt"
    trainer.save_checkpoint(str(ckpt))

    pl.seed_everything(1)
    resumed = _build(entry)
    # A fresh model starts with teacher == student, so equality below can only
    # come from the checkpoint.
    capture = _CaptureOnTrainStart()
    trainer = _trainer(tmp_path / "second", max_steps=5, callbacks=[capture])
    spt.Manager(
        trainer=trainer, module=resumed, data=_data(), seed=0, ckpt_path=str(ckpt)
    )()

    assert capture.global_step == 3
    for name in WRAPPERS:
        restored = capture.snapshot[name]
        _assert_state_equal(restored["teacher"], saved[name]["teacher"])
        _assert_state_equal(restored["student"], saved[name]["student"])
        torch.testing.assert_close(restored["ema"], saved[name]["ema"])

    assert trainer.global_step == 5
    assert all(torch.isfinite(p).all() for p in resumed.backbone.teacher.parameters())


def test_grad_checkpointing_is_honoured_and_leaves_results_unchanged():
    """``_encode`` unrolls the ViT, so it must re-apply timm's checkpointing."""

    def run(checkpointing):
        torch.manual_seed(0)
        model = _model()
        model.backbone.student.set_grad_checkpointing(checkpointing)
        global_views, local_views = _views()
        torch.manual_seed(1)
        out = model(global_views=global_views, local_views=local_views)
        out.loss.backward()
        grads = {
            n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None
        }
        return out.loss.detach(), grads

    with patch.object(
        timm.models, "checkpoint_seq", wraps=timm.models.checkpoint_seq
    ) as spy:
        loss_ckpt, grads_ckpt = run(True)
    assert spy.call_count == 2  # student global and local passes, never the teacher

    loss_plain, grads_plain = run(False)
    torch.testing.assert_close(loss_ckpt, loss_plain)
    assert grads_ckpt.keys() == grads_plain.keys()
    for name in grads_plain:
        torch.testing.assert_close(grads_ckpt[name], grads_plain[name])
