"""Distributed correctness checks for BayesNCL."""

from copy import deepcopy
from functools import partial

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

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
