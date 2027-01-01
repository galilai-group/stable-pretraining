"""Two-process distributed training tests for SCE."""

import pytest

from stable_pretraining.tests.distributed import _dist_harness as H


@pytest.mark.distributed
def test_sce_two_process_training():
    H.run_distributed(
        H.w_sce_two_process_training,
        world_size=2,
        backend="gloo",
    )


@pytest.mark.distributed
def test_sce_ddp_matches_single_process():
    H.run_distributed(
        H.w_sce_ddp_matches_single_process,
        world_size=2,
        backend="gloo",
    )
