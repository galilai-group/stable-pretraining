"""Integration checks for BayesNCL training."""

from copy import deepcopy
from functools import partial

import lightning as pl
import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torchmetrics.classification import MulticlassAccuracy

import stable_pretraining as spt
from stable_pretraining.methods.bayesncl.loss import bernoulli_kl, straight_through_gate
from stable_pretraining.tests.distributed import _dist_harness

pytestmark = pytest.mark.integration


class _CaptureValidation(pl.Callback):
    """Collect validation outputs for assertions."""

    def __init__(self):
        self.outputs = []

    def on_validation_batch_end(
        self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0
    ):
        self.outputs.append(outputs)


def _encoder():
    # Accepts [B, 3, 1, 1] inputs and the 224x224 probe used to detect D.
    return torch.nn.Sequential(
        torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(3, 4)
    )


def _model():
    model = spt.BayesNCL(
        encoder_name=_encoder(),
        projector_dims=(8, 6),
        kl_weight=0.3,
    )
    model.optim = {
        "representation": {
            "modules": "backbone|projector",
            "optimizer": {"type": "SGD", "lr": 0.01, "momentum": 0.9},
            "scheduler": {"type": "ExponentialLR", "gamma": 0.8},
            "interval": "step",
        },
        "gates": {
            "modules": "gating_head",
            "optimizer": {"type": "SGD", "lr": 0.0025, "momentum": 0.9},
            "scheduler": {"type": "ExponentialLR", "gamma": 0.8},
            "interval": "step",
        },
    }
    return model


@pytest.fixture
def disable_default_callbacks(monkeypatch):
    from stable_pretraining.callbacks.factories import _DEFAULT_CALLBACK_REGISTRY

    config = spt.get_config()
    monkeypatch.setattr(
        config,
        "_default_callbacks",
        {name: False for name in _DEFAULT_CALLBACK_REGISTRY},
    )
    monkeypatch.setattr(config, "_requeue_checkpoint", False)


def _ddp_matches_global_reference(rank, world_size, local_batch_size, result_dir):
    torch.set_num_threads(1)
    torch.manual_seed(3)
    model = spt.BayesNCL(
        encoder_name=_encoder(),
        projector_dims=(8, 6),
        kl_weight=0.3,
    ).double()
    reference = deepcopy(model)
    distributed = DistributedDataParallel(model)
    inputs = torch.randn(2, world_size * local_batch_size, 3, 1, 1, dtype=torch.double)

    features = torch.cat([reference.backbone(view) for view in inputs])
    raw = reference.projector(features)
    smooth = F.gelu(raw)
    projections = F.normalize(F.relu(raw).detach() + (smooth - smooth.detach()), dim=-1)
    gates, probabilities = straight_through_gate(
        reference.gating_head(features.detach())
    )
    z_i, z_j = F.normalize(projections * gates.float(), dim=-1).chunk(2)
    objective = reference.bayesncl_loss
    expected = _dist_harness._ref_ntxent_global(
        z_i, z_j, objective.contrastive_loss.temperature
    )
    expected = expected + objective.kl_weight * bernoulli_kl(
        probabilities, objective.prior_probability
    )
    expected.backward()

    start = rank * local_batch_size
    local_inputs = inputs[:, start : start + local_batch_size]
    actual = distributed(local_inputs[0], local_inputs[1]).loss
    actual.backward()
    mean_loss = actual.detach().clone()
    dist.all_reduce(mean_loss)
    torch.testing.assert_close(mean_loss / world_size, expected)
    for parameter, ref_parameter in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(parameter.grad, ref_parameter.grad)

    torch.optim.SGD(model.parameters(), lr=0.01).step()
    torch.optim.SGD(reference.parameters(), lr=0.01).step()
    for parameter, ref_parameter in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(parameter, ref_parameter)

    # The shared harness does not fail on timeouts; require every rank to finish.
    (result_dir / f"rank_{rank}").write_text("passed")


@pytest.mark.distributed
@pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires Gloo")
@pytest.mark.parametrize("local_batch_size", [1, 3])
def test_ddp_loss_gradients_and_update_match_global_batch(tmp_path, local_batch_size):
    worker = partial(
        _ddp_matches_global_reference,
        local_batch_size=local_batch_size,
        result_dir=tmp_path,
    )
    _dist_harness.run_distributed(worker, world_size=2, backend="gloo")
    for rank in range(2):
        assert (tmp_path / f"rank_{rank}").read_text() == "passed"


def test_resume_restores_both_optimizers_and_schedulers(
    tmp_path, disable_default_callbacks
):
    torch.manual_seed(3)
    initial = _model()
    # A fixed batch isolates checkpoint restoration from data ordering.
    batch = {"views": [{"image": torch.randn(4, 3, 1, 1)} for _ in range(2)]}
    data = spt.data.DataModule(train=DataLoader([batch], batch_size=None))

    def run(module, epochs, ckpt_path=None):
        trainer = pl.Trainer(
            accelerator="cpu",
            devices=1,
            max_epochs=epochs,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
            default_root_dir=tmp_path,
        )
        spt.Manager(
            trainer=trainer,
            module=module,
            data=data,
            seed=3,
            ckpt_path=ckpt_path,
            weights_only=False,
        )()
        return trainer

    reference = deepcopy(initial)
    reference_trainer = run(reference, 2)
    interrupted = deepcopy(initial)
    first_trainer = run(interrupted, 1)
    checkpoint = tmp_path / "bayesncl.ckpt"
    first_trainer.save_checkpoint(checkpoint)
    saved = torch.load(checkpoint, weights_only=False, map_location="cpu")
    assert len(saved["optimizer_states"]) == len(saved["lr_schedulers"]) == 2
    assert all(state["state"] for state in saved["optimizer_states"])

    resumed = deepcopy(initial)
    resumed_trainer = run(resumed, 2, str(checkpoint))
    assert first_trainer.global_step == 1
    assert resumed_trainer.global_step == reference_trainer.global_step == 2
    assert len(resumed_trainer.optimizers) == 2
    assert len(resumed_trainer.lr_scheduler_configs) == 2
    for component in ("backbone", "projector", "gating_head"):
        assert any(
            not torch.equal(parameter, saved["state_dict"][f"{component}.{name}"])
            for name, parameter in getattr(resumed, component).named_parameters()
        )
    for name, value in reference.state_dict().items():
        torch.testing.assert_close(resumed.state_dict()[name], value)
    for actual, expected in zip(
        resumed_trainer.optimizers, reference_trainer.optimizers
    ):
        torch.testing.assert_close(actual.state_dict(), expected.state_dict())
    for actual, expected in zip(
        resumed_trainer.lr_scheduler_configs, reference_trainer.lr_scheduler_configs
    ):
        torch.testing.assert_close(
            actual.scheduler.state_dict(), expected.scheduler.state_dict()
        )


def test_cpu_training_and_validation_with_linear_probe(
    tmp_path, disable_default_callbacks
):
    torch.manual_seed(3)
    model = _model()
    classifier = torch.nn.Linear(4, 2)
    probe = spt.OnlineProbe(
        model,
        name="linear_probe",
        input="embedding",
        target="label",
        probe=classifier,
        loss=torch.nn.CrossEntropyLoss(),
        optimizer={"type": "SGD", "lr": 0.1},
        metrics={"accuracy": MulticlassAccuracy(num_classes=2)},
    )
    before = {
        name: parameter.detach().clone() for name, parameter in model.named_parameters()
    }
    probe_before = classifier.weight.detach().clone()
    labels = torch.tensor([0, 1, 0, 1])
    batch = {
        "views": [{"image": torch.randn(4, 3, 1, 1), "label": labels} for _ in range(2)]
    }
    validation_batch = {"image": torch.randn(4, 3, 1, 1), "label": labels}
    data = spt.data.DataModule(
        train=DataLoader([batch, batch], batch_size=None),
        val=DataLoader([validation_batch], batch_size=None),
    )
    validation = _CaptureValidation()
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        default_root_dir=tmp_path,
        callbacks=[probe, validation],
    )
    spt.Manager(trainer=trainer, module=model, data=data, seed=3)()

    assert trainer.global_step == 2
    assert len(trainer.optimizers) == 3
    for component in ("backbone", "projector", "gating_head"):
        assert any(
            not torch.equal(parameter, before[f"{component}.{name}"])
            for name, parameter in getattr(model, component).named_parameters()
        )
    assert not torch.equal(classifier.weight, probe_before)
    assert torch.isfinite(trainer.callback_metrics["fit/loss"])
    assert torch.isfinite(trainer.callback_metrics["eval/linear_probe_accuracy"])
    assert len(validation.outputs) == 1
    output = validation.outputs[0]
    assert output["embedding"].shape == (4, 4)
    assert output["linear_probe_preds"].shape == (4, 2)
    torch.testing.assert_close(output["label"], labels)
    assert "loss" not in output
