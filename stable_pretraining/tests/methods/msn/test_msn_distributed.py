"""Two-process (gloo) DDP test for MSN and PMSN."""

import importlib
from functools import partial

import pytest
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from stable_pretraining.tests.distributed import _dist_harness as H


def _gradients(name, rank=0, world_size=1):
    smoke = importlib.import_module(f"stable_pretraining.tests.methods.{name}.smoke")
    model = smoke.build()
    model.mask_ratio = 0.0  # random masks would differ between the two runs
    views = [v.chunk(world_size)[rank] for v in smoke.tensor_inputs()[0]]
    net = DistributedDataParallel(model) if world_size > 1 else model
    net(*views).loss.backward()
    return {n: p.grad for n, p in model.named_parameters() if p.grad is not None}


def w_matches_full_batch(name, reference, rank, world_size):
    """DDP on the two halves of a batch == one process on the full batch."""
    gradients = _gradients(name, rank, world_size)
    torch.testing.assert_close(gradients, reference, rtol=1e-4, atol=1e-6)


@pytest.mark.unit
@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo unavailable")
@pytest.mark.parametrize("name", ["msn", "pmsn"])
def test_ddp_gradients_match_a_single_process(name):
    H.run_distributed(partial(w_matches_full_batch, name, _gradients(name)))
