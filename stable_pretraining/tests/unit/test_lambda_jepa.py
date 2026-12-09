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
from stable_pretraining.forward import (
    _lambda_jepa_invariance,
    _sacreg_generator,
    lambda_jepa,
)
from stable_pretraining.losses import SACRegLoss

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


# --- training and resuming through spt.Manager ------------------------------


def _small_lambdajepa(monkeypatch):
    import timm

    def tiny_vit(*args, **kwargs):
        return VisionTransformer(
            img_size=32,
            patch_size=8,
            embed_dim=24,
            depth=2,
            num_heads=3,
            num_classes=0,
            dynamic_img_size=True,
        )

    monkeypatch.setattr(timm, "create_model", tiny_vit)
    return spt.LambdaJEPA(
        encoder_name="tiny",
        projector=torch.nn.Linear(24, 8),
        z_slice_dim=8,
        h_slice_dim=16,
        z_queue_length=8,
        h_queue_length=8,
        optim={"optimizer": {"type": "AdamW", "lr": 1e-3}, "scheduler": "ConstantLR"},
    )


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
    _manager(_small_lambdajepa(monkeypatch), 1, tmp_path)()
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
    resumed = _small_lambdajepa(monkeypatch)
    manager = _manager(resumed, 2, tmp_path, ckpt_path, callbacks=[Snapshot()])
    manager()

    assert restored.keys() == saved_state.keys()
    for name, value in saved_state.items():
        torch.testing.assert_close(restored[name], value, msg=name)
    assert manager._trainer.global_step == 4
    assert resumed.slice_step == 4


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
        **{**SMALL_KWARGS, "projector": torch.nn.Linear(192, 16)},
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
    try:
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
