"""Two-process CPU/Gloo tests for DenseCL distributed queue synchronization."""

import os
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from stable_pretraining.forward import densecl
from stable_pretraining.tests.methods.densecl.test_densecl_unit import _Host, _two_views


def _ddp_queue_worker(rank, world_size, init_method, result_dir):
    dist.init_process_group(
        backend="gloo",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
    )

    try:
        torch.manual_seed(100)
        model = _Host(queue_size=64)
        model.train()

        # Different inputs on each rank ensure gathered keys are rank-specific.
        batch = _two_views(with_label=False)
        for view in batch["views"]:
            view["image"] += rank * 3.0

        output = densecl(model, batch)

        assert torch.isfinite(output["loss"])

        global_queue = model.callbacks_modules["densecl_global_queue"]
        dense_queue = model.callbacks_modules["densecl_dense_queue"]

        batch_size = batch["views"][0]["image"].shape[0]
        expected_count = world_size * 2 * batch_size
        assert global_queue.get().shape[0] == expected_count
        assert dense_queue.get().shape[0] == expected_count

        # Compare queue contents and pointers across ranks.
        gathered_global = [
            torch.empty_like(global_queue.get()) for _ in range(world_size)
        ]
        gathered_dense = [
            torch.empty_like(dense_queue.get()) for _ in range(world_size)
        ]

        dist.all_gather(gathered_global, global_queue.get().contiguous())
        dist.all_gather(gathered_dense, dense_queue.get().contiguous())

        for other in gathered_global[1:]:
            assert torch.equal(gathered_global[0], other)

        for other in gathered_dense[1:]:
            assert torch.equal(gathered_dense[0], other)

        torch.save(
            {
                "global_queue": global_queue.get(),
                "dense_queue": dense_queue.get(),
                "global_pointer": global_queue.pointer.clone(),
                "dense_pointer": dense_queue.pointer.clone(),
            },
            os.path.join(result_dir, f"rank{rank}.pt"),
        )
    finally:
        dist.destroy_process_group()


@pytest.mark.unit
def test_densecl_ddp_gathers_identical_queues_on_all_ranks():
    world_size = 2

    with tempfile.TemporaryDirectory() as result_dir:
        init_file = os.path.join(result_dir, "gloo_init")
        init_method = f"file://{init_file}"

        mp.spawn(
            _ddp_queue_worker,
            args=(world_size, init_method, result_dir),
            nprocs=world_size,
            join=True,
        )

        rank0 = torch.load(os.path.join(result_dir, "rank0.pt"), weights_only=True)
        rank1 = torch.load(os.path.join(result_dir, "rank1.pt"), weights_only=True)

        for key in ("global_queue", "dense_queue", "global_pointer", "dense_pointer"):
            assert torch.equal(rank0[key], rank1[key]), key
