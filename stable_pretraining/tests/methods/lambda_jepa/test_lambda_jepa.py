"""Unit tests for λ-JEPA (LambdaJEPA, the lambda_jepa forward) and SACReg."""

from copy import deepcopy
from typing import List

import lightning as pl
import pytest
import torch
import torch.distributed as dist
from timm.models.vision_transformer import VisionTransformer
from torch.utils.data import DataLoader

import stable_pretraining as spt
from stable_pretraining._config import get_config
from stable_pretraining.forward import lambda_jepa
from stable_pretraining.losses import SACRegLoss
from stable_pretraining.methods.lambda_jepa.forward import (
    _lambda_jepa_invariance,
    _sacreg_generator,
)

pytestmark = pytest.mark.unit

TINY_VIT = "vit_tiny_patch16_224"
B = 4
V = 3
C, H, W = 3, 224, 224

SMALL_KWARGS = dict(
    encoder_name=TINY_VIT,
    h_slice_dim=128,
    z_queue_length=0,
    h_queue_length=0,
    ema_target=False,
)


def _views() -> List[torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    return [torch.randn(B, C, H, W, generator=g) for _ in range(V)]


def _batch(views: List[torch.Tensor]) -> dict:
    return {"views": [{"image": view} for view in views]}


# --- SACReg -----------------------------------------------------------------


def test_sacreg_matches_manual_computation():
    torch.manual_seed(0)
    x = (torch.randn(64, 16) * 2.0 + 0.5).requires_grad_()
    value = SACRegLoss(slice_dim=8, eps=1e-4)(x, torch.Generator().manual_seed(0))

    q, _ = torch.linalg.qr(
        torch.randn(16, 8, generator=torch.Generator().manual_seed(0))
    )
    p = x @ q
    mu = p.mean(0)
    cov = (p - mu).T @ (p - mu) / (p.size(0) - 1) + 1e-4 * torch.eye(8)
    expected = 0.5 * (mu.square().sum() + cov.trace() - torch.logdet(cov) - 8) / 8

    assert torch.allclose(value, expected, atol=1e-5)
    (grad,) = torch.autograd.grad(value, x)
    (expected_grad,) = torch.autograd.grad(expected, x)
    torch.testing.assert_close(grad, expected_grad)


def test_sacreg_statistic_includes_queued_inputs():
    torch.manual_seed(0)
    loss = SACRegLoss(slice_dim=8, queue_length=16)
    loss(torch.randn(16, 16))
    queued = loss.queue.get().clone()

    x = torch.randn(16, 16)
    value = loss(x, torch.Generator().manual_seed(0))
    expected = SACRegLoss(slice_dim=8)(
        torch.cat([x, queued]), torch.Generator().manual_seed(0)
    )
    assert torch.allclose(value, expected, atol=1e-5)


def test_sacreg_queue_keeps_previous_inputs_detached():
    loss = SACRegLoss(slice_dim=8, queue_length=32)
    for _ in range(3):
        loss(torch.randn(16, 8, requires_grad=True))
    queued = loss.queue.get()
    assert queued.shape == (32, 8)
    assert not queued.requires_grad


@pytest.mark.parametrize("scale", [1e2, 1e4, 1e6])
@pytest.mark.parametrize("spread", [1.0, 0.0])
def test_sacreg_stays_finite_on_large_collapsed_inputs(scale, spread):
    # Centers on one direction (spread 1) or all identical (spread 0): the
    # covariance has rank one or zero.
    g = torch.Generator().manual_seed(0)
    direction = torch.nn.functional.normalize(torch.randn(32, generator=g), dim=0)
    coefficients = 1 + spread * torch.randn(64, 1, generator=g)
    x = (scale * coefficients * direction).requires_grad_()

    value = SACRegLoss(slice_dim=16)(x, torch.Generator().manual_seed(0))
    value.backward()

    assert torch.isfinite(value)
    assert torch.isfinite(x.grad).all()


# --- forward / backward -----------------------------------------------------


def test_lambdajepa_forward_backward():
    model = spt.LambdaJEPA(**SMALL_KWARGS)
    model.train()
    output = model(_batch(_views()), stage="fit")

    assert output["loss"].ndim == 0
    assert torch.isfinite(output["loss"])
    assert output["embedding"].shape == (V * B, model.embed_dim)

    output["loss"].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads, "no parameter received a gradient"
    assert any(g.abs().sum() > 0 for g in grads)


def test_lambdajepa_loss_is_weighted_sum_of_terms():
    model = spt.LambdaJEPA(**SMALL_KWARGS)
    model.train()
    output = model(_batch(_views()), stage="fit")

    expected = (
        model.w_inv * output["inv_loss"]
        + model.beta_z * output["sacreg_z_loss"]
        + model.beta_h * output["sacreg_h_loss"]
    )
    assert torch.allclose(output["loss"], expected, atol=1e-6)


def test_lambdajepa_returns_labels_of_all_views():
    model = spt.LambdaJEPA(**SMALL_KWARGS)
    model.train()
    labels = torch.arange(B)
    batch = {"views": [{"image": view, "label": labels} for view in _views()]}
    output = model(batch, stage="fit")
    torch.testing.assert_close(output["label"], labels.repeat(V))


def test_composable_forward_matches_method_class():
    model = spt.LambdaJEPA(**SMALL_KWARGS)
    model.train()
    module = spt.Module(
        forward=lambda_jepa,
        **{
            name: deepcopy(getattr(model, name))
            for name in ("backbone", "projector", "sacreg_z", "sacreg_h")
        },
        w_inv=model.w_inv,
        beta_z=model.beta_z,
        beta_h=model.beta_h,
    )
    module.register_buffer("slice_step", torch.zeros((), dtype=torch.long))
    module.train()

    torch.manual_seed(0)
    actual = module(_batch(_views()), stage="fit")
    torch.manual_seed(0)
    expected = model(_batch(_views()), stage="fit")
    for key in ("loss", "inv_loss", "sacreg_z_loss", "sacreg_h_loss", "embedding"):
        torch.testing.assert_close(actual[key], expected[key])


def test_lambdajepa_invariance_is_mean_over_view_pairs():
    z = torch.randn(4, 5, 6)
    pairs = [(z[u] - z[w]).square().mean() for u in range(4) for w in range(u + 1, 4)]
    assert torch.allclose(_lambda_jepa_invariance(z), torch.stack(pairs).mean())


def test_lambdajepa_invariance_with_target_keeps_the_pairwise_scale():
    z = torch.randn(3, 5, 6)
    target = torch.randn(5, 6)
    expected = (z - target).square().mean() * (2 * 3 / (3 - 1))
    assert torch.allclose(_lambda_jepa_invariance(z, target), expected)


def test_lambdajepa_slice_generator_is_seeded_by_the_step():
    model = spt.LambdaJEPA(**SMALL_KWARGS)
    first = torch.randn(4, generator=_sacreg_generator(model, torch.device("cpu")))
    second = torch.randn(4, generator=_sacreg_generator(model, torch.device("cpu")))
    assert model.slice_step == 2
    assert torch.equal(
        first, torch.randn(4, generator=torch.Generator().manual_seed(0))
    )
    assert not torch.equal(first, second)


def test_lambdajepa_projector_and_backbone_slices_are_independent():
    model = spt.LambdaJEPA(**SMALL_KWARGS)
    generator = _sacreg_generator(model, torch.device("cpu"))
    assert not torch.equal(
        torch.randn(8, 8, generator=generator), torch.randn(8, 8, generator=generator)
    )


def test_lambdajepa_ema_target_forward_backward():
    model = spt.LambdaJEPA(**{**SMALL_KWARGS, "ema_target": True})
    model.train()
    output = model(_batch(_views()), stage="fit")

    assert torch.isfinite(output["loss"])
    output["loss"].backward()
    assert model.backbone.student.patch_embed.proj.weight.grad is not None
    assert model.backbone.teacher.patch_embed.proj.weight.grad is None


def test_lambdajepa_ema_invariance_targets_the_teacher_view_center():
    torch.manual_seed(0)
    model = spt.LambdaJEPA(**{**SMALL_KWARGS, "ema_target": True, "drop_path_rate": 0})
    model.train()
    # Move the teacher away from the student, as EMA updates do.
    with torch.no_grad():
        for p in model.backbone.teacher.parameters():
            p.add_(0.05 * torch.randn_like(p))
        for p in model.projector.teacher.parameters():
            p.mul_(1.5)
    views = _views()
    output = model(_batch(views), stage="fit")

    images = torch.cat(views)
    with torch.no_grad():
        z = model.projector.student(model.backbone.student(images)).view(V, B, -1)
        teacher = model.projector.teacher(model.backbone.teacher(images))
        target = teacher.view(V, B, -1).mean(0)
    expected = (z - target).square().mean() * (2 * V / (V - 1))
    torch.testing.assert_close(output["inv_loss"], expected)


def test_lambdajepa_terms_use_view_centers_and_teacher_center():
    model = spt.LambdaJEPA(
        **{**SMALL_KWARGS, "ema_target": True, "drop_path_rate": 0.0}
    )
    model.train()
    views = _views()
    output = model(_batch(views), stage="fit")

    with torch.no_grad():
        images = torch.cat(views)
        h = model.backbone.student(images).view(V, B, -1)
        z = model.projector.student(h.reshape(V * B, -1)).view(V, B, -1)
        teacher = model.projector.teacher(model.backbone.teacher(images))
        center = teacher.view(V, B, -1).mean(0)
        generator = torch.Generator().manual_seed(0)
        sacreg_z = SACRegLoss(slice_dim=128)(z.mean(0), generator)
        sacreg_h = SACRegLoss(slice_dim=128)(h.mean(0), generator)
    torch.testing.assert_close(
        output["inv_loss"], (z - center).square().mean() * (2 * V / (V - 1))
    )
    torch.testing.assert_close(output["sacreg_z_loss"], sacreg_z)
    torch.testing.assert_close(output["sacreg_h_loss"], sacreg_h)


@pytest.mark.parametrize("n_views", [0, 1])
def test_lambdajepa_training_requires_two_views(n_views):
    model = spt.LambdaJEPA(**SMALL_KWARGS)
    model.train()
    with pytest.raises(ValueError, match="at least 2 views"):
        model(_batch(_views()[:n_views]), stage="fit")


@pytest.mark.parametrize("ema_target", [False, True])
def test_lambdajepa_eval_mode_returns_embedding_without_loss(ema_target):
    model = spt.LambdaJEPA(**{**SMALL_KWARGS, "ema_target": ema_target})
    model.eval()
    images = _views()[0]
    labels = torch.arange(B)

    with torch.no_grad():
        output = model({"image": images, "label": labels}, stage="validate")
        backbone = model.backbone.student if ema_target else model.backbone
        expected = backbone(images)

    assert "loss" not in output
    assert output["embedding"].shape == (B, model.embed_dim)
    torch.testing.assert_close(output["embedding"], expected)
    torch.testing.assert_close(output["label"], labels)


def test_lambdajepa_eval_mode_embeds_every_view_without_loss():
    model = spt.LambdaJEPA(**SMALL_KWARGS)
    model.eval()
    views = _views()
    with torch.no_grad():
        output = model(_batch(views), stage="validate")
        expected = model.backbone(torch.cat(views))
    assert "loss" not in output
    torch.testing.assert_close(output["embedding"], expected)
    assert model.slice_step == 0


# --- method-class tensor API -------------------------------------------------


@pytest.mark.parametrize("ema_target", [False, True])
@pytest.mark.parametrize("n_views", [2, 3])
def test_lambdajepa_tensor_views_match_the_forward_function(ema_target, n_views):
    torch.manual_seed(0)
    model = spt.LambdaJEPA(**{**SMALL_KWARGS, "ema_target": ema_target})
    model.train()
    reference = deepcopy(model)
    reference.log = lambda *args, **kwargs: None
    views = _views()[:n_views]

    # Same seed before each call: drop path draws from the global generator.
    torch.manual_seed(1)
    output = model(*views) if n_views == 2 else model(views)
    torch.manual_seed(1)
    expected = reference(_batch(views), stage="fit")

    assert isinstance(output, spt.methods.lambda_jepa.LambdaJEPAOutput)
    torch.testing.assert_close(output.loss, expected["loss"])
    torch.testing.assert_close(output.inv_loss, expected["inv_loss"])
    torch.testing.assert_close(output.sacreg_z_loss, expected["sacreg_z_loss"])
    torch.testing.assert_close(output.sacreg_h_loss, expected["sacreg_h_loss"])
    torch.testing.assert_close(output.embedding, expected["embedding"])
    assert model.slice_step == reference.slice_step == 1

    output.loss.backward()
    expected["loss"].backward()
    for (name, actual), (_, target) in zip(
        model.named_parameters(), reference.named_parameters()
    ):
        if target.grad is None:
            assert actual.grad is None, name
        else:
            torch.testing.assert_close(actual.grad, target.grad, msg=name)


@pytest.mark.parametrize("ema_target", [False, True])
def test_lambdajepa_single_tensor_returns_student_embedding_and_no_loss(ema_target):
    model = spt.LambdaJEPA(**{**SMALL_KWARGS, "ema_target": ema_target})
    model.eval()
    if ema_target:  # Make the teacher differ from the student.
        with torch.no_grad():
            for p in model.backbone.teacher.parameters():
                p.add_(0.05 * torch.randn_like(p))
    images = _views()[0]
    with torch.no_grad():
        output = model(images)
        backbone = model.backbone.student if ema_target else model.backbone
        expected = backbone(images)
    assert output.loss is None
    assert "projection" not in output
    torch.testing.assert_close(output.embedding, expected)


def test_lambdajepa_eval_tensor_views_do_not_advance_the_slices():
    # Tensor calls in eval mode run the forward function with stage "validate":
    # embeddings only, no loss and no SACReg slices drawn.
    model = spt.LambdaJEPA(**SMALL_KWARGS)
    model.eval()
    with torch.no_grad():
        first = model(_views())
        second = model(_views())
    assert model.slice_step == 0
    assert first.loss is None and second.loss is None
    torch.testing.assert_close(first.embedding, second.embedding)


def test_lambdajepa_rejects_ambiguous_inputs():
    model = spt.LambdaJEPA(**SMALL_KWARGS)
    views = _views()
    with pytest.raises(ValueError, match="either a list of views"):
        model(views[:2], views[2])
    with pytest.raises(ValueError, match="needs a stage"):
        model(_batch(views))


def test_lambdajepa_batch_dict_accepts_the_stage_positionally():
    model = spt.LambdaJEPA(**SMALL_KWARGS)
    model.train()
    views = _views()
    twin = deepcopy(model)
    torch.manual_seed(0)
    expected = twin(_batch(views), stage="fit")
    torch.manual_seed(0)
    output = model(_batch(views), "fit")
    for key in ("loss", "inv_loss", "sacreg_z_loss", "sacreg_h_loss", "embedding"):
        torch.testing.assert_close(output[key], expected[key])


# --- training and resuming through spt.Manager ------------------------------


def _small_lambdajepa():
    model = spt.LambdaJEPA(
        encoder_name=VisionTransformer(
            img_size=32,
            patch_size=8,
            embed_dim=24,
            depth=2,
            num_heads=3,
            num_classes=0,
            dynamic_img_size=True,
        ),
        projector_dims=(8,),
        z_slice_dim=8,
        h_slice_dim=16,
        z_queue_length=8,
        h_queue_length=8,
    )
    model.optim = {
        "optimizer": {"type": "AdamW", "lr": 1e-3},
        "scheduler": "ConstantLR",
    }
    return model


def _manager(module, max_epochs, tmp_path, ckpt_path=None, callbacks=()):
    g = torch.Generator().manual_seed(0)
    samples = [
        {"views": [{"image": torch.randn(3, 32, 32, generator=g)} for _ in range(2)]}
        for _ in range(8)
    ]
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=max_epochs,
        callbacks=list(callbacks),
        default_root_dir=str(tmp_path),
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )
    data = spt.data.DataModule(train=DataLoader(samples, batch_size=4))
    return spt.Manager(
        trainer=trainer,
        module=module,
        data=data,
        ckpt_path=ckpt_path,
        weights_only=False if ckpt_path else None,
    )


def test_lambdajepa_resumes_teacher_queues_and_slice_step(monkeypatch, tmp_path):
    # The Manager writes run_dir/checkpoints/last.ckpt only with requeue checkpoints on.
    monkeypatch.setattr(get_config(), "requeue_checkpoint", True)
    torch.manual_seed(0)
    _manager(_small_lambdajepa(), 1, tmp_path)()
    (ckpt_path,) = tmp_path.glob("**/last.ckpt")
    saved = torch.load(ckpt_path, weights_only=False)
    assert saved["global_step"] == 2
    saved_state = saved["state_dict"]
    assert saved_state["slice_step"] == 2
    assert bool(saved_state["sacreg_z.queue.filled"])
    assert bool(saved_state["sacreg_h.queue.filled"])
    # The EMA teacher has moved away from the student.
    assert not torch.equal(
        saved_state["backbone.teacher.patch_embed.proj.weight"],
        saved_state["backbone.student.patch_embed.proj.weight"],
    )

    restored = {}

    class Snapshot(pl.Callback):
        def on_train_start(self, trainer, pl_module):
            restored.update(deepcopy(pl_module.state_dict()))

    torch.manual_seed(1)
    resumed = _small_lambdajepa()
    manager = _manager(resumed, 2, tmp_path, ckpt_path, callbacks=[Snapshot()])
    manager()

    assert restored.keys() == saved_state.keys()
    for name, value in saved_state.items():
        torch.testing.assert_close(restored[name], value, msg=name)
    assert manager._trainer.global_step == 4
    assert resumed.slice_step == 4


def test_lambdajepa_trains_with_an_online_probe(tmp_path):
    torchmetrics = pytest.importorskip("torchmetrics")
    g = torch.Generator().manual_seed(0)
    train = [
        {
            "views": [
                {"image": torch.randn(3, 32, 32, generator=g), "label": i % 2}
                for _ in range(2)
            ]
        }
        for i in range(8)
    ]
    val = [
        {"image": torch.randn(3, 32, 32, generator=g), "label": i % 2} for i in range(4)
    ]
    torch.manual_seed(0)
    module = _small_lambdajepa()
    probe = spt.callbacks.OnlineProbe(
        module,
        name="lp",
        input="embedding",
        target="label",
        probe=torch.nn.Linear(24, 2),
        loss=torch.nn.CrossEntropyLoss(),
        metrics={"top1": torchmetrics.classification.MulticlassAccuracy(2)},
    )
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        callbacks=[probe],
        default_root_dir=str(tmp_path),
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        enable_checkpointing=False,
        num_sanity_val_steps=0,
    )
    data = spt.data.DataModule(
        train=DataLoader(train, batch_size=4), val=DataLoader(val, batch_size=4)
    )
    spt.Manager(trainer=trainer, module=module, data=data)()
    assert trainer.global_step == 2
    assert module.slice_step == 2
    assert "eval/lp_top1" in trainer.callback_metrics


# --- distributed ------------------------------------------------------------


def _two_rank_sacreg(rank, rendezvous):
    from datetime import timedelta

    torch.set_num_threads(1)
    torch.manual_seed(0)
    full = torch.randn(32, 16)
    reference = full.clone().requires_grad_()
    expected = SACRegLoss(slice_dim=8)(reference, torch.Generator().manual_seed(0))
    expected.backward()

    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=45),
    )
    try:
        local = full[rank * 16 : (rank + 1) * 16].clone().requires_grad_()
        value = SACRegLoss(slice_dim=8)(local, torch.Generator().manual_seed(0))
        torch.testing.assert_close(value, expected)
        value.backward()
        # Both ranks consume the gathered batch, so backward sums two copies
        # of the gradient of the global objective.
        torch.testing.assert_close(
            local.grad, 2 * reference.grad[rank * 16 : (rank + 1) * 16]
        )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo unavailable")
def test_two_rank_sacreg_matches_full_batch_value_and_gradient(tmp_path):
    torch.multiprocessing.spawn(
        _two_rank_sacreg,
        args=((tmp_path / "two-rank-rendezvous").as_uri(),),
        nprocs=2,
        join=True,
    )


def _two_rank_lambdajepa(rank, rendezvous):
    from datetime import timedelta

    from torch.nn.parallel import DistributedDataParallel

    torch.set_num_threads(1)
    torch.manual_seed(0)
    # A linear projector and no drop path, so both runs see the same statistics.
    model = spt.LambdaJEPA(
        **SMALL_KWARGS,
        projector_dims=(16,),
        z_slice_dim=8,
        drop_path_rate=0.0,
    )
    model.train()
    reference = deepcopy(model)
    views = _views()
    expected = reference(_batch(views), stage="fit")["loss"]
    expected.backward()

    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=45),
    )

    # Run the body in its own function so its DDP model is freed before the
    # process group is destroyed (its destructor can hang the worker at exit).
    def _run() -> None:
        ddp = DistributedDataParallel(model)
        local = [v[rank * 2 : (rank + 1) * 2] for v in views]
        loss = ddp(_batch(local), stage="fit")["loss"]
        loss.backward()
        mean_loss = loss.detach().clone()
        dist.all_reduce(mean_loss)
        torch.testing.assert_close(mean_loss / 2, expected.detach())
        for (name, actual), (_, target) in zip(
            model.named_parameters(), reference.named_parameters()
        ):
            torch.testing.assert_close(
                actual.grad, target.grad, atol=1e-2, rtol=1e-3, msg=name
            )

    try:
        _run()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo unavailable")
def test_two_rank_lambdajepa_matches_full_batch_loss_and_gradients(tmp_path):
    torch.multiprocessing.spawn(
        _two_rank_lambdajepa,
        args=((tmp_path / "two-rank-rendezvous").as_uri(),),
        nprocs=2,
        join=True,
    )
