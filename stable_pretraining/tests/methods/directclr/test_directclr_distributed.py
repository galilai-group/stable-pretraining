"""CPU/Gloo parity with a global dense loss, including DDP parameter gradients."""

import time
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from stable_pretraining.losses import CLIPLoss
from stable_pretraining.tests.methods.directclr.test_directclr import reference

pytestmark = pytest.mark.distributed


def _parity_worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=90),
    )

    # Run the body in its own function so its DDP model is freed before the
    # process group is destroyed (its destructor can hang the worker at exit).
    def _run() -> None:
        torch.manual_seed(31)
        inputs1, inputs2 = (
            torch.randn(6, 4, dtype=torch.float64),
            torch.randn(6, 4, dtype=torch.float64),
        )
        encoder = nn.Linear(4, 5, bias=False).double()
        ref_encoder = nn.Linear(4, 5, bias=False).double()
        ref_encoder.load_state_dict(encoder.state_dict())
        encoder = DistributedDataParallel(encoder)
        indices = slice(rank * 3, (rank + 1) * 3)
        local = CLIPLoss(0.1)(encoder(inputs1[indices]), encoder(inputs2[indices]))
        expected = reference(ref_encoder(inputs1), ref_encoder(inputs2))
        mean_loss = local.detach().clone()
        dist.all_reduce(mean_loss)
        torch.testing.assert_close(mean_loss / 2, expected)
        local.backward()
        expected.backward()
        torch.testing.assert_close(encoder.module.weight.grad, ref_encoder.weight.grad)

    try:
        _run()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo backend unavailable")
def test_real_two_process_global_value_and_ddp_gradients(tmp_path):
    rendezvous = (tmp_path / "rendezvous").as_uri()
    context = mp.spawn(_parity_worker, args=(rendezvous,), nprocs=2, join=False)
    # Spawn imports the CUDA-enabled torch wheel in each CPU worker; cold
    # shared filesystems can take longer than the collectives themselves.
    deadline = time.monotonic() + 240
    try:
        while not context.join(timeout=1):
            if time.monotonic() > deadline:
                pytest.fail("DirectCLR distributed test timed out")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
