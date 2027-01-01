"""Focused tests for TS2Vec encoder, hierarchical loss, and temporal crops."""

from copy import deepcopy
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import lightning as pl
import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import stable_pretraining as spt
from stable_pretraining._config import get_config
from stable_pretraining.callbacks.factories import _DEFAULT_CALLBACK_REGISTRY
from stable_pretraining.callbacks import TS2VecAveraging

from stable_pretraining.backbone.ts2vec import TS2VecEncoder
from stable_pretraining.methods.ts2vec.forward import _ts2vec_crops
from stable_pretraining.losses import TS2VecLoss
from stable_pretraining.methods.ts2vec import TS2Vec, TS2VecOutput
from stable_pretraining.tests.utils import BoringTrainer


def _dense_pair_loss(z1: torch.Tensor, z2: torch.Tensor, dim: int) -> torch.Tensor:
    """Reference pair loss using explicit candidate indexing and cross entropy."""
    first = torch.cat((z1, z2), dim=dim)
    second = first.transpose(dim, dim + 1)
    similarity = torch.matmul(first, second)
    size = z1.shape[dim]
    # Move the contrast axis to the end, then form one row per anchor.
    similarity = similarity.movedim(dim, -2)
    rows = []
    targets = []
    for anchor in range(2 * size):
        keep = torch.arange(2 * size, device=z1.device) != anchor
        positive = (anchor + size) % (2 * size)
        candidate_indices = torch.arange(2 * size, device=z1.device)[keep]
        rows.append(similarity[..., anchor, :][..., keep])
        targets.append((candidate_indices == positive).nonzero().item())
    logits = torch.stack(rows, dim=-2)
    target = torch.tensor(targets, dtype=torch.long, device=z1.device)
    return F.cross_entropy(
        logits.reshape(-1, 2 * size - 1), target.repeat(logits.shape[0])
    )


def _dense_hierarchical_reference(
    z1: torch.Tensor, z2: torch.Tensor, alpha: float, temporal_unit: int
) -> torch.Tensor:
    """Dense hierarchical objective, independently excluding each self-logit."""
    total = z1.sum() * 0
    levels = 0
    depth = 0
    while z1.size(1) > 1:
        if alpha:
            # At each timestamp, the batch is the contrast axis.
            total = total + alpha * _dense_pair_loss(
                z1.transpose(0, 1), z2.transpose(0, 1), 1
            )
        if depth >= temporal_unit and alpha < 1:
            # At each series, time is the contrast axis.
            total = total + (1 - alpha) * _dense_pair_loss(z1, z2, 1)
        z1 = F.max_pool1d(z1.transpose(1, 2), 2).transpose(1, 2)
        z2 = F.max_pool1d(z2.transpose(1, 2), 2).transpose(1, 2)
        depth += 1
        levels += 1
    if z1.size(1) == 1:
        if alpha:
            total = total + alpha * _dense_pair_loss(
                z1.transpose(0, 1), z2.transpose(0, 1), 1
            )
        levels += 1
    return total / levels


@pytest.mark.unit
@pytest.mark.parametrize("temporal_unit", [0, 1, 2])
def test_ts2vec_loss_matches_dense_reference_values_and_gradients(temporal_unit):
    torch.manual_seed(23)
    actual_a = torch.randn(3, 7, 4, dtype=torch.float64, requires_grad=True)
    actual_b = torch.randn(3, 7, 4, dtype=torch.float64, requires_grad=True)
    expected_a = actual_a.detach().clone().requires_grad_()
    expected_b = actual_b.detach().clone().requires_grad_()

    actual = TS2VecLoss(alpha=0.37, temporal_unit=temporal_unit)(actual_a, actual_b)
    expected = _dense_hierarchical_reference(
        expected_a, expected_b, 0.37, temporal_unit
    )
    actual_grads = torch.autograd.grad(actual, (actual_a, actual_b))
    expected_grads = torch.autograd.grad(expected, (expected_a, expected_b))

    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-9, atol=1e-10)


@pytest.mark.unit
@pytest.mark.parametrize("alpha", [0.0, 1.0])
@pytest.mark.parametrize("temporal_unit", [0, 2])
def test_ts2vec_loss_alpha_endpoints_and_temporal_unit(alpha, temporal_unit):
    torch.manual_seed(7)
    z1 = torch.randn(2, 9, 3)
    z2 = torch.randn(2, 9, 3)
    actual = TS2VecLoss(alpha=alpha, temporal_unit=temporal_unit)(z1, z2)
    expected = _dense_hierarchical_reference(z1, z2, alpha, temporal_unit)
    torch.testing.assert_close(actual, expected)


@pytest.mark.unit
def test_ts2vec_loss_single_sample_and_single_time_are_finite():
    # Either contrastive axis alone remains meaningful; only both degenerate
    # together produce the all-zero objective.
    for batch, time in ((1, 5), (3, 1)):
        z1 = torch.randn(batch, time, 2)
        z2 = torch.randn(batch, time, 2)
        assert torch.isfinite(TS2VecLoss()(z1, z2))


@pytest.mark.unit
@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("scale", [1e2, 1e4])
@pytest.mark.parametrize(
    "dtype,autocast",
    [
        (torch.float32, False),
        (torch.float32, True),
        (torch.float16, True),
        (torch.bfloat16, True),
    ],
)
def test_ts2vec_large_logits_have_finite_loss_and_gradients(
    alpha: float, scale: float, dtype: torch.dtype, autocast: bool
) -> None:
    generator = torch.Generator().manual_seed(71)
    z1 = (torch.randn(3, 7, 4, generator=generator) * scale).to(dtype).requires_grad_()
    z2 = (torch.randn(3, 7, 4, generator=generator) * scale).to(dtype).requires_grad_()
    objective = TS2VecLoss(alpha=alpha)
    expected = objective(z1.detach().float(), z2.detach().float())

    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        loss = objective(z1, z2)

    assert loss.ndim == 0
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss)
    assert loss > 0
    torch.testing.assert_close(loss, expected, rtol=0, atol=0)
    for gradient in torch.autograd.grad(loss, (z1, z2)):
        assert torch.isfinite(gradient).all()
        assert torch.count_nonzero(gradient) > 0


@pytest.mark.unit
def test_ts2vec_loss_both_axes_one_is_differentiable_zero():
    batch, time = 1, 1
    z1 = torch.randn(batch, time, 2, requires_grad=True)
    z2 = torch.randn(batch, time, 2, requires_grad=True)
    loss = TS2VecLoss()(z1, z2)
    assert loss.ndim == 0
    assert loss.item() == 0
    grad1, grad2 = torch.autograd.grad(loss, (z1, z2))
    assert torch.count_nonzero(grad1) == 0
    assert torch.count_nonzero(grad2) == 0


@pytest.mark.unit
@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"alpha": -0.1}, "alpha"),
        ({"alpha": 1.1}, "alpha"),
        ({"temporal_unit": -1}, "temporal_unit"),
    ],
)
def test_ts2vec_loss_rejects_invalid_configuration(kwargs, message):
    with pytest.raises((TypeError, ValueError), match=message):
        TS2VecLoss(**kwargs)


@pytest.mark.unit
@pytest.mark.parametrize(
    "z1,z2",
    [
        (torch.randn(4, 5), torch.randn(4, 5)),
        (torch.randn(2, 5, 3), torch.randn(3, 5, 3)),
        (torch.randn(2, 5, 3), torch.randn(2, 4, 3)),
        (torch.randn(2, 5, 3), torch.randn(2, 5, 4)),
    ],
)
def test_ts2vec_loss_rejects_invalid_tensor_shapes(z1, z2):
    with pytest.raises((TypeError, ValueError)):
        TS2VecLoss()(z1, z2)


@pytest.mark.unit
def test_ts2vec_encoder_shapes_nan_handling_and_input_immutability():
    encoder = TS2VecEncoder(input_dims=3, output_dims=8, hidden_dims=4, depth=2).eval()
    x = torch.randn(2, 7, 3)
    x[0, 2, 1] = float("nan")
    original = x.clone()

    y = encoder(x)

    assert y.shape == (2, 7, 8)
    assert torch.isfinite(y).all()
    assert torch.equal(torch.isnan(x), torch.isnan(original))
    assert torch.equal(torch.nan_to_num(x), torch.nan_to_num(original))
    valid = ~x.isnan().any(dim=-1)
    expected = encoder(torch.nan_to_num(x), mask=valid)
    torch.testing.assert_close(y, expected)


@pytest.mark.unit
def test_ts2vec_encoder_eval_is_deterministic_and_supports_mask_modes():
    torch.manual_seed(11)
    encoder = TS2VecEncoder(input_dims=2, output_dims=6, hidden_dims=4, depth=2).eval()
    x = torch.randn(2, 5, 2)
    first = encoder(x)
    second = encoder(x)
    torch.testing.assert_close(first, second)

    all_false = encoder(x, mask="all_false")
    boolean_false = encoder(x, mask=torch.zeros(2, 5, dtype=torch.bool))
    all_true = encoder(x, mask="all_true")
    assert all_false.shape == all_true.shape == first.shape
    torch.testing.assert_close(all_false, boolean_false)
    assert not torch.equal(all_false, all_true)
    for mask in ("binomial", "all_true", "all_false"):
        result = encoder(x, mask=mask)
        assert result.shape == first.shape
        assert torch.isfinite(result).all()


@pytest.mark.unit
@pytest.mark.parametrize("x", [torch.randn(5, 3), torch.randn(2, 5, 4)])
def test_ts2vec_encoder_rejects_invalid_input_shape(x):
    encoder = TS2VecEncoder(input_dims=3, output_dims=4, hidden_dims=4, depth=1)
    with pytest.raises((TypeError, ValueError)):
        encoder(x)


@pytest.mark.unit
def test_ts2vec_encoder_rejects_unknown_mask():
    encoder = TS2VecEncoder(input_dims=2, output_dims=4, hidden_dims=4, depth=1)
    with pytest.raises((TypeError, ValueError), match="mask"):
        encoder(torch.randn(2, 5, 2), mask="unknown")


@pytest.mark.unit
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_ts2vec_crop_views_preserve_their_shared_temporal_alignment(seed):
    torch.manual_seed(seed)
    # Each time value identifies its original location, making alignment explicit.
    x = torch.arange(4 * 13 * 2, dtype=torch.float32).reshape(4, 13, 2)
    view1, view2, overlap = _ts2vec_crops(x, temporal_unit=1)

    assert 2 ** (1 + 1) <= overlap <= min(view1.size(1), view2.size(1))
    torch.testing.assert_close(view1[:, -overlap:], view2[:, :overlap])
    assert view1.shape[0] == view2.shape[0] == x.shape[0]
    assert view1.shape[2] == view2.shape[2] == x.shape[2]
    torch.testing.assert_close(
        x, torch.arange(4 * 13 * 2, dtype=torch.float32).reshape(4, 13, 2)
    )


@pytest.mark.unit
def test_ts2vec_method_returns_timestamp_and_pooled_embeddings_and_train_loss():
    torch.manual_seed(31)
    model = TS2Vec(
        input_dims=2,
        output_dims=6,
        hidden_dims=4,
        depth=1,
        alpha=0.5,
        temporal_unit=0,
    )
    batch = {"series": torch.randn(2, 12, 2)}

    model.eval()
    eval_result = model(batch, stage="val")
    assert eval_result["timestamp_embedding"].shape == (2, 12, 6)
    assert eval_result["embedding"].shape == (2, 6)
    assert "loss" not in eval_result

    model.train()
    train_result = model({"series": batch["series"].clone()}, stage="train")
    assert train_result["timestamp_embedding"].ndim == 3
    assert train_result["embedding"].shape == (2, 6)
    assert train_result["loss"].ndim == 0
    assert torch.isfinite(train_result["loss"])
    train_result["loss"].backward()
    assert any(parameter.grad is not None for parameter in model.parameters())


def _model() -> TS2Vec:
    """Build a small deterministic TS2Vec model for lifecycle checks."""
    return TS2Vec(input_dims=2, output_dims=3, hidden_dims=4, depth=1)


def _set_gradients(module: torch.nn.Module, value: float) -> None:
    """Assign identical finite gradients to all parameters."""
    for parameter in module.parameters():
        parameter.grad = torch.full_like(parameter, value)


def _assert_state_is_average(
    actual: dict[str, torch.Tensor], snapshots: list[dict[str, torch.Tensor]]
) -> None:
    """Check that every averaged tensor includes each supplied snapshot once."""
    for name, value in actual.items():
        expected = torch.stack([state[name] for state in snapshots]).mean(dim=0)
        torch.testing.assert_close(value, expected)


@pytest.mark.unit
def test_post_step_hook_counts_only_backbone_optimizer_updates():
    torch.manual_seed(41)
    model = _model()
    average = model.averaged_backbone
    initial = deepcopy(model.backbone.state_dict())
    snapshots = [initial]
    backbone_optimizer = torch.optim.SGD(model.backbone.parameters(), lr=0.01)
    unrelated_parameter = torch.nn.Parameter(torch.tensor(1.0))
    unrelated_optimizer = torch.optim.SGD([unrelated_parameter], lr=0.1)
    callback = TS2VecAveraging()
    callback.on_fit_start(
        SimpleNamespace(optimizers=[backbone_optimizer, unrelated_optimizer]), model
    )

    assert average.n_averaged.item() == 1
    for step in range(3):
        _set_gradients(model.backbone, (step + 1) / 100)
        backbone_optimizer.step()
        backbone_optimizer.zero_grad(set_to_none=True)
        snapshots.append(deepcopy(model.backbone.state_dict()))
        assert average.n_averaged.item() == step + 2
        _assert_state_is_average(average.module.state_dict(), snapshots)

    unrelated_parameter.grad = torch.ones_like(unrelated_parameter)
    unrelated_optimizer.step()
    assert average.n_averaged.item() == 4

    callback.on_fit_end(SimpleNamespace(), model)
    _set_gradients(model.backbone, 0.2)
    backbone_optimizer.step()
    assert average.n_averaged.item() == 4


@pytest.mark.unit
def test_post_step_hook_skips_fused_amp_update_on_overflow():
    torch.manual_seed(43)
    model = _model()
    average = model.averaged_backbone
    optimizer = torch.optim.AdamW(model.backbone.parameters(), lr=0.01, fused=True)
    callback = TS2VecAveraging()
    callback.on_fit_start(SimpleNamespace(optimizers=[optimizer]), model)
    scaler = torch.amp.GradScaler("cpu")

    # A real fused AMP step advances the average.
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(model.backbone(torch.ones(2, 8, 2)).sum()).backward()
    scaler.step(optimizer)
    scaler.update()
    assert average.n_averaged.item() == 2

    # Fused AdamW's kernel skips parameter updates on overflow, but step hooks
    # still run. The TS2Vec average must therefore remain unchanged as well.
    before_parameters = deepcopy(model.backbone.state_dict())
    before_average = deepcopy(average.module.state_dict())
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(model.backbone(torch.ones(2, 8, 2)).sum()).backward()
    next(model.backbone.parameters()).grad.fill_(float("inf"))
    scaler.step(optimizer)
    scaler.update()

    assert average.n_averaged.item() == 2
    for name, value in model.backbone.state_dict().items():
        torch.testing.assert_close(value, before_parameters[name])
    for name, value in average.module.state_dict().items():
        torch.testing.assert_close(value, before_average[name])
    callback.on_fit_end(SimpleNamespace(), model)


@pytest.mark.unit
def test_average_checkpoint_roundtrip_resumes_with_exact_running_average():
    torch.manual_seed(17)
    model = _model()
    optimizer = torch.optim.SGD(model.backbone.parameters(), lr=0.02)
    callback = TS2VecAveraging()
    callback.on_fit_start(SimpleNamespace(optimizers=[optimizer]), model)
    snapshots = [deepcopy(model.backbone.state_dict())]

    for value in (0.05, -0.02, 0.09):
        _set_gradients(model.backbone, value)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        snapshots.append(deepcopy(model.backbone.state_dict()))

    checkpoint = BytesIO()
    torch.save(model.state_dict(), checkpoint)
    checkpoint.seek(0)
    state = torch.load(checkpoint, weights_only=True)

    resumed = _model()
    resumed.load_state_dict(state)
    resumed_optimizer = torch.optim.SGD(resumed.backbone.parameters(), lr=0.02)
    resumed_callback = TS2VecAveraging()
    resumed_callback.on_fit_start(
        SimpleNamespace(optimizers=[resumed_optimizer]), resumed
    )
    assert resumed.averaged_backbone.n_averaged.item() == len(snapshots)
    _assert_state_is_average(resumed.averaged_backbone.module.state_dict(), snapshots)

    _set_gradients(resumed.backbone, -0.04)
    resumed_optimizer.step()
    snapshots.append(deepcopy(resumed.backbone.state_dict()))
    assert resumed.averaged_backbone.n_averaged.item() == len(snapshots)
    _assert_state_is_average(resumed.averaged_backbone.module.state_dict(), snapshots)
    resumed_callback.on_fit_end(SimpleNamespace(), resumed)
    callback.on_fit_end(SimpleNamespace(), model)


class _SeriesDataset(Dataset):
    """Tiny dict dataset for one short Trainer fit."""

    def __init__(self) -> None:
        self.series = torch.randn(6, 8, 2)

    def __len__(self) -> int:
        return len(self.series)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {"series": self.series[index]}


class _CaptureBackbone(pl.Callback):
    """Capture the backbone after each actual training update."""

    def __init__(self) -> None:
        super().__init__()
        self.snapshots: list[dict[str, torch.Tensor]] = []

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        self.snapshots.append(deepcopy(pl_module.backbone.state_dict()))


@pytest.mark.unit
def test_tiny_trainer_average_includes_initial_state_and_each_optimizer_step(
    monkeypatch: pytest.MonkeyPatch,
):
    torch.manual_seed(53)
    config = get_config()
    monkeypatch.setattr(
        config,
        "_default_callbacks",
        {key: False for key in _DEFAULT_CALLBACK_REGISTRY},
    )
    monkeypatch.setattr(config, "_requeue_checkpoint", False)
    model = _model()
    snapshots = [deepcopy(model.backbone.state_dict())]
    capture = _CaptureBackbone()
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        trainer = pl.Trainer(
            max_steps=3,
            num_sanity_val_steps=0,
            enable_checkpointing=False,
            enable_progress_bar=False,
            logger=False,
            accelerator="cpu",
            devices=1,
            callbacks=[capture],
        )
        trainer.fit(model, DataLoader(_SeriesDataset(), batch_size=2))
    finally:
        torch.set_num_threads(previous_threads)

    snapshots.extend(capture.snapshots)
    assert trainer.global_step == 3
    assert len(capture.snapshots) == 3
    assert model.averaged_backbone.n_averaged.item() == 1 + trainer.global_step
    _assert_state_is_average(model.averaged_backbone.module.state_dict(), snapshots)


@pytest.mark.unit
def test_manager_checkpoint_resume_preserves_average_and_optimizer_hook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(73)
    config = get_config()
    monkeypatch.setattr(
        config,
        "_default_callbacks",
        {key: False for key in _DEFAULT_CALLBACK_REGISTRY},
    )
    monkeypatch.setattr(config, "_default_loggers", {"registry": False})
    monkeypatch.setattr(config, "_requeue_checkpoint", False)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.delenv("SLURM_RESTART_COUNT", raising=False)

    class StopAfterEpoch(_CaptureBackbone):
        """Stop at a checkpoint boundary without shortening the learning-rate schedule."""

        def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: TS2Vec) -> None:
            trainer.should_stop = True

    model = _model()
    snapshots = [deepcopy(model.backbone.state_dict())]
    capture = StopAfterEpoch()
    data = spt.data.DataModule(train=DataLoader(_SeriesDataset(), batch_size=2))
    trainer_kwargs = dict(
        accelerator="cpu",
        devices=1,
        precision="32-true",
        # Batch-end snapshots require exactly one optimizer update per batch.
        accumulate_grad_batches=1,
        num_sanity_val_steps=0,
        enable_checkpointing=False,
        logger=False,
        default_root_dir=str(tmp_path),
    )
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        trainer = BoringTrainer(max_steps=6, callbacks=[capture], **trainer_kwargs)
        manager = spt.Manager(trainer=trainer, module=model, data=data, seed=73)
        manager()
        snapshots.extend(capture.snapshots)
        assert trainer.global_step == len(capture.snapshots) == 3
        assert model.averaged_backbone.n_averaged.item() == len(snapshots)
        _assert_state_is_average(model.averaged_backbone.module.state_dict(), snapshots)

        checkpoint = tmp_path / "ts2vec.ckpt"
        manager.save_checkpoint(str(checkpoint), verbose=False)
        saved = torch.load(checkpoint, weights_only=False)
        assert saved["global_step"] == trainer.global_step
        assert saved["optimizer_states"][0]["state"]
        for name, value in model.averaged_backbone.state_dict().items():
            torch.testing.assert_close(
                saved["state_dict"][f"averaged_backbone.{name}"], value, rtol=0, atol=0
            )

        class CheckResumedAverage(_CaptureBackbone):
            """Check restored state before updates and averaging after every update."""

            def on_train_start(self, trainer: pl.Trainer, pl_module: TS2Vec) -> None:
                assert trainer.global_step == saved["global_step"]
                for name, value in pl_module.averaged_backbone.state_dict().items():
                    torch.testing.assert_close(
                        value,
                        saved["state_dict"][f"averaged_backbone.{name}"],
                        rtol=0,
                        atol=0,
                    )

            def on_train_batch_end(
                self,
                trainer: pl.Trainer,
                pl_module: TS2Vec,
                outputs: dict[str, torch.Tensor],
                batch: dict[str, torch.Tensor],
                batch_idx: int,
            ) -> None:
                super().on_train_batch_end(
                    trainer, pl_module, outputs, batch, batch_idx
                )
                assert trainer.global_step == saved["global_step"] + len(self.snapshots)
                assert pl_module.averaged_backbone.n_averaged.item() == (
                    len(snapshots) + len(self.snapshots)
                )
                _assert_state_is_average(
                    pl_module.averaged_backbone.module.state_dict(),
                    snapshots + self.snapshots,
                )

        resumed = _model()
        assert resumed.averaged_backbone.n_averaged.item() == 1
        resumed_capture = CheckResumedAverage()
        resumed_trainer = BoringTrainer(
            max_steps=6, callbacks=[resumed_capture], **trainer_kwargs
        )
        spt.Manager(
            trainer=resumed_trainer,
            module=resumed,
            data=data,
            seed=73,
            ckpt_path=str(checkpoint),
            weights_only=False,
        )()
    finally:
        torch.set_num_threads(previous_threads)

    for fitted_trainer in (trainer, resumed_trainer):
        assert (
            sum(
                isinstance(callback, TS2VecAveraging)
                for callback in fitted_trainer.callbacks
            )
            == 1
        )
    assert resumed_trainer.global_step == 6
    assert len(resumed_capture.snapshots) == 3
    snapshots.extend(resumed_capture.snapshots)
    assert all(
        any(not torch.equal(before[name], after[name]) for name in before)
        for before, after in zip(snapshots, snapshots[1:])
    )
    assert resumed.averaged_backbone.n_averaged.item() == len(snapshots) == 7
    _assert_state_is_average(resumed.averaged_backbone.module.state_dict(), snapshots)


@pytest.mark.unit
def test_loss_keeps_float32_dot_products_inside_cpu_autocast():
    torch.manual_seed(67)
    z1 = torch.randn(2, 5, 4)
    z2 = torch.randn(2, 5, 4)
    loss = TS2VecLoss()
    expected = loss(z1, z2)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = loss(z1, z2)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.unit
def test_ts2vec_class_two_view_tensor_api_matches_dense_reference():
    torch.manual_seed(5)
    model = TS2Vec(
        input_dims=2, output_dims=5, hidden_dims=4, depth=2, alpha=0.4
    ).double()
    model.train()
    series = torch.randn(3, 20, 2, dtype=torch.float64)
    view1, view2 = series[:, :14], series[:, 6:]

    torch.manual_seed(99)
    out = model(view1, view2, overlap=8)
    torch.manual_seed(99)
    z1 = model.backbone(view1)[:, -8:]
    z2 = model.backbone(view2)[:, :8]
    expected = _dense_hierarchical_reference(z1, z2, 0.4, 0)

    assert isinstance(out, TS2VecOutput)
    torch.testing.assert_close(out.loss, expected, rtol=1e-10, atol=1e-10)
    assert out.embedding.shape == (6, 5)
    assert out.timestamp_embedding.shape == (6, 8, 5)
    out.loss.backward()
    assert any(p.grad is not None for p in model.backbone.parameters())
    assert all(p.grad is None for p in model.averaged_backbone.parameters())


@pytest.mark.unit
def test_ts2vec_class_single_view_in_eval_uses_averaged_encoder_without_loss():
    torch.manual_seed(6)
    model = _model()
    series = torch.randn(2, 9, 2)
    with torch.no_grad():
        for parameter in model.backbone.parameters():
            parameter.add_(1.0)
    out = model.eval()(series)
    expected = model.averaged_backbone(series)
    assert out.loss is None
    torch.testing.assert_close(out.timestamp_embedding, expected)
    torch.testing.assert_close(out.embedding, expected.amax(dim=1))
    assert not torch.allclose(out.timestamp_embedding, model.backbone.eval()(series))


@pytest.mark.unit
def test_ts2vec_class_accepts_the_stage_by_keyword_or_position():
    # OnlineProbe calls ``module.forward(batch, stage)`` positionally.
    model = _model().eval()
    batch = {"series": torch.randn(2, 9, 2)}
    by_keyword = model(batch, stage="validate")
    by_position = model(batch, "validate")
    torch.testing.assert_close(by_keyword["embedding"], by_position["embedding"])
    model.train()
    torch.manual_seed(0)
    out = model({"series": batch["series"].clone()}, "fit")
    assert out["loss"].ndim == 0 and torch.isfinite(out["loss"])


@pytest.mark.unit
def test_ts2vec_class_rejects_ambiguous_calls():
    model = _model()
    series = torch.randn(2, 9, 2)
    with pytest.raises(ValueError, match="stage"):
        model({"series": series})
    with pytest.raises(ValueError, match="overlap"):
        model(series[:, :5], series[:, 2:])
    with pytest.raises(ValueError, match="overlap"):
        model(series[:, :5], series[:, 2:], overlap=6)


@pytest.mark.unit
def test_ts2vec_default_optimizer_is_constant_lr_adamw():
    model = _model()
    assert model.optim["optimizer"] == {
        "type": "AdamW",
        "lr": 0.001,
        "weight_decay": 0.01,
    }
    assert model.optim["scheduler"] == {"type": "ConstantLR", "factor": 1.0}
