"""Two-process (gloo) DDP tests for local Deep InfoMax.

Local DIM draws its negatives from the other images of the batch and does no
cross-device gathering, so under DDP every rank only contrasts its own slice.
These tests spawn 2 CPU processes and check that behavior and that DDP
training (including the prior term) stays consistent across ranks.
"""

import pytest

from stable_pretraining.tests.distributed import _dist_harness as H


@pytest.mark.distributed
class TestLocalDIMDDP:
    """Local DIM under a real two-process DDP group."""

    def test_negatives_are_per_rank(self):
        H.run_distributed(H.w_dim_ddp_uses_local_negatives, world_size=2)

    def test_trains_with_prior_and_stays_in_sync(self):
        H.run_distributed(H.w_dim_ddp_trains_with_prior, world_size=2)
