"""COSTAR trains with unequal rank-local valid-prefix counts under DDP."""

from copy import deepcopy
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

import stable_pretraining as spt


def _costar_ddp_worker(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(23)
    model = spt.COSTAR(2, 1, 1, 1, d_model=6, num_heads=2, dropout=0.0)
    reference = deepcopy(model)
    prefix_counts = (1, 3)
    batches = []
    for count in prefix_counts:
        mask = torch.arange(4)[None] < count
        history = torch.randn(1, 4, 4).masked_fill(~mask[..., None], float("nan"))
        batches.append(
            {
                "dynamic_history": history,
                "static_features": torch.randn(1, 1),
                "valid_mask": mask,
                "views": (history, history + 0.1),
            }
        )

    # A single-process mean of the two separate rank objectives is the DDP reference.
    reference_losses = [reference(batch, stage="fit")["loss"] for batch in batches]
    assert reference_losses[0].item() == 0.0
    assert reference_losses[1].item() > 0.0
    torch.stack(reference_losses).mean().backward()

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
        optimizer = torch.optim.Adam(model.parameters(with_callbacks=False), lr=1e-3)
        reference_optimizer = torch.optim.Adam(
            reference.parameters(with_callbacks=False), lr=1e-3
        )
        output = ddp(batches[rank], stage="fit")
        expected_shape = (2 * prefix_counts[rank], 6)
        assert output["prediction"].shape == output["target"].shape == expected_shape
        torch.testing.assert_close(output["loss"], reference_losses[rank])
        output["loss"].backward()

        for actual, expected in zip(
            model.parameters(), reference.parameters(), strict=True
        ):
            torch.testing.assert_close(actual.grad, expected.grad)
        assert any(
            param.grad is not None and torch.count_nonzero(param.grad)
            for param in model.encoder.parameters()
        )
        optimizer.step()
        reference_optimizer.step()
        # The EMA step TeacherStudentCallback runs after each optimizer step.
        model.backbone.update_teacher()
        reference.backbone.update_teacher()
        torch.testing.assert_close(model.state_dict(), reference.state_dict())

    try:
        _run()
    finally:
        dist.destroy_process_group()


@pytest.mark.unit
@pytest.mark.distributed
@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo unavailable")
def test_costar_ddp_uses_rank_local_valid_prefix_negatives(tmp_path: Path) -> None:
    try:
        torch.multiprocessing.spawn(
            _costar_ddp_worker,
            args=((tmp_path / "costar-rendezvous").as_uri(),),
            nprocs=2,
            join=True,
        )
    except torch.multiprocessing.ProcessRaisedException as error:
        if "unsupported gloo device" not in str(error):
            raise
        pytest.skip("This PyTorch build has no usable Gloo transport.")
