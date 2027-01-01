"""Two-process (gloo) tests of where LeHami's SIGReg statistics are computed.

SIGReg in :class:`~stable_pretraining.losses.LeHamiLoss` is computed across the
batch at each frame. On two CPU processes, these pin down that it tests the
global batch (with the matching gradient), whether the loss is built before
the process group, as under Lightning and ``spt.Manager``, or after it.
"""

import pytest

from stable_pretraining.tests.distributed import _dist_harness as H
from stable_pretraining.tests.distributed import _lehami_workers as W


@pytest.mark.distributed
class TestLeHamiSIGRegDDP:
    """SIGReg tests the global batch on every rank."""

    def test_global_when_built_before_process_group(self):
        H.run_distributed(
            W.w_sigreg_is_global_when_built_before_init, world_size=2, backend="gloo"
        )

    def test_global_when_built_after_process_group(self):
        H.run_distributed(
            W.w_sigreg_is_global_when_built_after_init, world_size=2, backend="gloo"
        )
