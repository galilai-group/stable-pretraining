"""Two-process (gloo, CPU) tests for the key queues of MoCo v2 and PIRL."""

import pytest

from stable_pretraining.tests.distributed import _dist_harness as H


@pytest.mark.distributed
@pytest.mark.parametrize(
    "worker",
    [
        H.w_mocov2_queue_gets_keys_of_every_rank,
        H.w_pirl_queue_gets_keys_of_every_rank,
    ],
)
def test_queue_gets_keys_of_every_rank(worker):
    H.run_distributed(worker, world_size=2, backend="gloo")
