"""Two-process (gloo) tests of the SimDINOv2 coding-rate term under DDP.

The coding rate scales the batch covariance by the world size and can
optionally ``all_reduce`` it across ranks (``reduce_cov``). Neither path can be
exercised by a single-process run, where ``get_world_size()`` is 1 and
``all_reduce`` is a no-op.
"""

import pytest

from stable_pretraining.tests.distributed import _dist_harness as H
from stable_pretraining.tests.distributed import _simdinov2_workers as W


@pytest.mark.distributed
class TestSimDINOv2CodingRateDDP:
    """The coding rate must see the global batch, not just the local shard."""

    def test_reduce_cov_matches_full_batch_single_process(self):
        H.run_distributed(W.w_reduce_cov_matches_full_batch, world_size=2)

    def test_local_cov_scales_by_world_size(self):
        H.run_distributed(W.w_local_cov_scales_by_world_size, world_size=2)

    def test_full_loss_runs_and_backprops(self):
        H.run_distributed(W.w_full_loss_runs_and_backprops, world_size=2)
