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

import stable_pretraining as spt
from stable_pretraining.losses.bayesncl import bernoulli_kl, straight_through_gate
from stable_pretraining.tests.distributed import _dist_harness

pytestmark = pytest.mark.integration


def _ddp_matches_global_reference(rank, world_size, local_batch_size, result_dir):
    torch.set_num_threads(1)
    torch.manual_seed(3)
    model = spt.BayesNCL(
        encoder_name=torch.nn.Linear(3, 4),
        embed_dim=4,
        projector_dims=(8, 6),
        kl_weight=0.3,
    ).double()
    reference = deepcopy(model)
    distributed = DistributedDataParallel(model)
    inputs = torch.randn(2, world_size * local_batch_size, 3, dtype=torch.double)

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


def test_resume_restores_both_optimizers_and_schedulers(tmp_path, monkeypatch):
    from stable_pretraining.callbacks.factories import _DEFAULT_CALLBACK_REGISTRY

    config = spt.get_config()
    monkeypatch.setattr(
        config,
        "_default_callbacks",
        {name: False for name in _DEFAULT_CALLBACK_REGISTRY},
    )
    monkeypatch.setattr(config, "_requeue_checkpoint", False)
    torch.manual_seed(3)
    initial = spt.BayesNCL(
        encoder_name=torch.nn.Linear(3, 4),
        embed_dim=4,
        projector_dims=(8, 6),
        kl_weight=0.3,
    )
    initial.optim = {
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
    # A fixed batch isolates checkpoint restoration from data ordering.
    batch = {"views": [{"image": torch.randn(4, 3)} for _ in range(2)]}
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
