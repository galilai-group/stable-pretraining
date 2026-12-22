"""Unit tests for IWM-specific behavior."""

from copy import deepcopy

import lightning as pl
import pytest
import torch
import torch.nn.functional as F
import torchmetrics
from torch.utils.data import DataLoader

import stable_pretraining as spt
from stable_pretraining.methods.iwm import IWM, IWMOutput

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
        encoder_name=_tiny_vit(),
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


def test_iwm_tensor_api_matches_batch_dict():
    model = _model()
    source, target, action = _inputs()

    from_dict = _forward(model, source, target, action)
    torch.manual_seed(0)
    from_tensors = model(source, target, action)

    assert isinstance(from_tensors, IWMOutput)
    torch.testing.assert_close(from_tensors.loss, from_dict["loss"])
    torch.testing.assert_close(from_tensors.embedding, from_dict["embedding"])
    torch.testing.assert_close(from_tensors.predictions, from_dict["predictions"])

    embed_only = model(source)
    assert embed_only.loss.item() == 0.0
    assert embed_only.embedding.shape == (B, 192)
    assert embed_only.predictions is None
    with pytest.raises(ValueError, match="action"):
        model(source, target)


def test_iwm_batch_dict_stage_dispatch():
    model = _model()
    source, target, action = _inputs()
    batch = {"source": {"image": source}, "target": {"image": target}, "action": action}

    torch.manual_seed(0)
    keyword = model(batch, stage="fit")
    torch.manual_seed(0)
    positional = model(batch, "fit")
    torch.testing.assert_close(keyword["loss"], positional["loss"])
    with pytest.raises(ValueError, match="stage"):
        model(batch)


def test_iwm_matches_float64_reference():
    """Loss and every gradient match an independent float64 IWM implementation."""
    model = _model().double()
    with torch.no_grad():  # teacher != student, so swapping them is caught
        for p in model.encoder.teacher.parameters():
            p.add_(0.01 * torch.randn_like(p))
    source, target, action = (t.double() for t in _inputs())

    torch.manual_seed(123)
    out = model(source, target, action)
    out.loss.backward()
    grads = {
        n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None
    }
    model.zero_grad(set_to_none=True)

    # Reference: same RNG state reproduces the mask; everything else rebuilt
    torch.manual_seed(123)
    student, teacher = model.encoder.student, model.encoder.teacher
    masks = model.masking(student.patch_embed(source), 4, 4)
    tgt_idx, ctx_idx = masks.target_idx[0], masks.context_idx[0]
    assert sorted(tgt_idx.tolist() + ctx_idx.tolist()) == list(range(16))

    def encode(enc, images, idx):
        x = enc.vit.patch_embed(images) + enc.vit.pos_embed[:, 1:]  # no CLS
        x = x[:, idx]
        for block in enc.vit.blocks:
            x = block(x)
        return enc.vit.norm(x)

    context = encode(student, source, ctx_idx)
    with torch.no_grad():
        h = encode(teacher, target, torch.arange(16))
        h = F.layer_norm(h, h.shape[-1:])[:, tgt_idx]
    pred = model.predictor
    c = pred.context_proj(context) + pred.pos_embed[:, ctx_idx]
    q = pred.mask_token.expand(B, len(tgt_idx), -1) + pred.pos_embed[:, tgt_idx]
    net = pred.query_cond_net  # feature conditioning: 3-layer MLP with ReLU
    a = action[:, None].expand(-1, len(tgt_idx), -1)
    q = net[4](F.relu(net[2](F.relu(net[0](torch.cat([q, a], -1))))))
    x = torch.cat([c, q], 1)
    for block in pred.blocks:
        x = block(x)
    y = pred.output_proj(pred.final_norm(x)[:, -len(tgt_idx) :])
    ref = ((y - h) ** 2).sum(-1).mean() / h.shape[-1]
    ref.backward()

    torch.testing.assert_close(out.loss, ref, rtol=0, atol=1e-10)
    assert not any(n.startswith("encoder.teacher") for n in grads)
    for n, p in model.named_parameters():
        expected = p.grad if p.grad is not None else torch.zeros_like(p)
        torch.testing.assert_close(
            grads.get(n, torch.zeros_like(p)), expected, rtol=0, atol=1e-10, msg=n
        )


def test_iwm_trains_with_online_probe():
    model = _trainable_model(seed=0, ema_decay_start=0.9)
    samples = [
        {
            "source": {"image": torch.randn(3, 64, 64), "label": i % 2},
            "target": {"image": torch.randn(3, 64, 64), "label": i % 2},
            "action": torch.randn(ACTION_DIM),
        }
        for i in range(8)
    ]
    val = [{"image": torch.randn(3, 64, 64), "label": i % 2} for i in range(4)]
    data = spt.data.DataModule(
        train=DataLoader(samples, batch_size=4), val=DataLoader(val, batch_size=4)
    )

    probe = spt.callbacks.OnlineProbe(
        model,
        name="probe",
        input="embedding",
        target="label",
        probe=torch.nn.Linear(192, 2),
        loss=torch.nn.CrossEntropyLoss(),
        metrics={"acc": torchmetrics.classification.MulticlassAccuracy(2)},
    )
    trainer = _trainer(2, probe)
    spt.Manager(trainer=trainer, module=model, data=data, seed=0)()
    assert trainer.global_step == 2
    assert torch.isfinite(trainer.callback_metrics["fit/loss"])
    assert any("probe" in key for key in trainer.callback_metrics)


# --- reviewer tests: action required, embed-only path, paper reference ---


def _batch(source, target, action):
    return {"source": {"image": source}, "target": {"image": target}, "action": action}


def test_iwm_tensor_call_needs_the_action():
    model = _model()
    source, target, _ = _inputs()
    with pytest.raises(ValueError, match="action"):
        model(source, target)


def test_iwm_without_target_returns_embedding_and_zero_loss():
    model = _model()
    source, target, action = _inputs()

    out = model(source)
    assert out.loss.item() == 0.0
    assert out.predictions is None and out.targets is None
    model.eval()
    expected = model({"image": source}, stage="validate")["embedding"]
    torch.testing.assert_close(out.embedding, expected)
    # Eval mode ignores the target: embedding of the source only, loss 0
    eval_out = model(source, target, action)
    assert eval_out.loss.item() == 0.0
    torch.testing.assert_close(eval_out.embedding, expected)


# --- float64 reference -----------------------------------------------------


def _ref_encode(enc, images, idx):
    """ViT on the patches at ``idx`` (no class token), written from timm's parts."""
    vit = enc.vit
    x = vit.patch_embed(images)
    x = x + vit.pos_embed[:, vit.num_prefix_tokens :]
    x = torch.stack([x[b, idx[b]] for b in range(x.shape[0])])
    for blk in vit.blocks:
        x = blk(x)
    return vit.norm(x)


def _ref_loss(model, source, target, action, context_idx, target_idx):
    """Garrido et al. 2024, Eq. 1 (mean over masked patches, as in I-JEPA).

    L = mean_{i in M_x} || p(f(x_ctx), a, m)_i - LN(f_ema(y))_i ||^2, where the
    mask tokens get position embeddings, are concatenated with the action and
    mixed by a 3-layer ReLU MLP (Appendix A.1).
    """
    P = model.predictor
    B = source.shape[0]
    z_ctx = _ref_encode(model.encoder.student, source, context_idx)
    with torch.no_grad():
        all_idx = torch.arange(source.shape[-2] * source.shape[-1] // 256)
        z_y = _ref_encode(model.encoder.teacher, target, all_idx.expand(B, -1))
        z_y = torch.stack([z_y[b, target_idx[b]] for b in range(B)])
        z_y = (z_y - z_y.mean(-1, keepdim=True)) / torch.sqrt(
            z_y.var(-1, unbiased=False, keepdim=True) + 1e-5
        )
    pos = P.pos_embed[0]
    ctx = P.context_proj(z_ctx) + pos[context_idx]
    m = P.mask_token.expand(B, target_idx.shape[1], -1) + pos[target_idx]
    a = action[:, None, :].expand(-1, m.shape[1], -1)
    h = torch.cat([m, a], dim=-1)
    lin = [mod for mod in P.query_cond_net if isinstance(mod, torch.nn.Linear)]
    assert len(lin) == 3
    h = torch.relu(h @ lin[0].weight.T + lin[0].bias)
    h = torch.relu(h @ lin[1].weight.T + lin[1].bias)
    h = h @ lin[2].weight.T + lin[2].bias
    x = torch.cat([ctx, h], dim=1)
    for blk in P.blocks:
        x = blk(x)
    pred = P.output_proj(P.final_norm(x)[:, ctx.shape[1] :])
    return ((pred - z_y) ** 2).mean()


@pytest.mark.parametrize("path", ["class", "forward_fn"])
def test_iwm_matches_paper_float64_reference(path):
    model = _model().double()
    source, target, action = (t.double() for t in _inputs())

    captured = {}
    masking_forward = model.masking.forward

    def capture(*args, **kwargs):
        out = masking_forward(*args, **kwargs)
        captured["mask"] = out
        return out

    model.masking.forward = capture
    torch.manual_seed(0)
    if path == "class":
        loss = model(source, target, action).loss
    else:
        loss = spt.forward.iwm(model, _batch(source, target, action), "fit")["loss"]
    mask = captured["mask"]
    ref = _ref_loss(model, source, target, action, mask.context_idx, mask.target_idx)

    params = [
        p
        for p in [*model.encoder.student.parameters(), *model.predictor.parameters()]
        if p.requires_grad
    ]
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    ref_grads = torch.autograd.grad(ref, params, allow_unused=True)

    torch.testing.assert_close(loss, ref, rtol=1e-10, atol=1e-12)
    n_nonzero = 0
    for g, rg in zip(grads, ref_grads):
        g = torch.zeros_like(rg) if g is None and rg is not None else g
        rg = torch.zeros_like(g) if rg is None and g is not None else rg
        if g is None:
            continue
        torch.testing.assert_close(g, rg, rtol=1e-8, atol=1e-12)
        n_nonzero += int(g.abs().sum() > 0)
    assert n_nonzero > 10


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
