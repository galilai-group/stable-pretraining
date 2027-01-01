"""Multi-process (gloo) correctness tests for ``utils.all_gather`` / ``all_reduce``.

These spawn 2 CPU processes via the shared spawn harness and assert the
collectives actually gather/reduce across ranks — the behavior that a
single-GPU unit run cannot exercise. Regression for the bug where the wrappers
discarded the functional collective's return value and silently echoed the
local input.
"""

import pytest
import torch.distributed as dist

from stable_pretraining.tests.distributed import _dist_harness as H


@pytest.mark.distributed
class TestCollectives:
    """all_gather / all_reduce must move data across ranks, with autograd."""

    def test_all_gather_gathers_all_ranks(self):
        H.run_distributed(H.w_all_gather_values, world_size=2, backend="gloo")

    def test_all_gather_is_autograd_aware(self):
        H.run_distributed(H.w_all_gather_grad, world_size=2, backend="gloo")

    def test_all_reduce_sums(self):
        H.run_distributed(H.w_all_reduce_sum, world_size=2, backend="gloo")

    def test_barlow_twins_matches_single_process(self):
        H.run_distributed(H.w_barlow_matches_single_proc, world_size=2, backend="gloo")

    def test_ssley_matches_global_batch(self):
        H.run_distributed(H.w_ssley_matches_global_batch, world_size=2, backend="gloo")

    def test_vibcreg_matches_single_process(self):
        H.run_distributed(H.w_vibcreg_matches_single_proc, world_size=2, backend="gloo")

    def test_contrastive_losses_run_under_ddp(self):
        H.run_distributed(H.w_contrastive_runs_under_ddp, world_size=2, backend="gloo")

    def test_ntxent_cross_gpu_negatives_match_global(self):
        H.run_distributed(
            H.w_ntxent_crossgpu_matches_global, world_size=2, backend="gloo"
        )

    @pytest.mark.skipif(
        not dist.is_available() or not dist.is_gloo_available(),
        reason="Gloo backend unavailable",
    )
    def test_rince_cross_rank_loss_and_gradients_match_global(self):
        H.run_distributed(H.w_rince_matches_global, world_size=2, backend="gloo")

    def test_clip_cross_gpu_negatives_match_global(self):
        H.run_distributed(
            H.w_clip_crossgpu_matches_global, world_size=2, backend="gloo"
        )

    def test_siglip_cross_gpu_negatives_match_global(self):
        H.run_distributed(
            H.w_siglip_crossgpu_matches_global, world_size=2, backend="gloo"
        )

    def test_siglip_ddp_grads_match_single_process(self):
        H.run_distributed(
            H.w_siglip_ddp_grads_match_single_process, world_size=2, backend="gloo"
        )

    def test_spectral_loss_ddp_gradients_match_single_process(self):
        H.run_distributed(
            H.w_spectral_loss_grads_match_single_process, world_size=2, backend="gloo"
        )

    def test_cplearn_gathered_prior_matches_global(self):
        H.run_distributed(
            H.w_cplearn_gather_matches_global, world_size=2, backend="gloo"
        )

    def test_cmc_forward_runs_under_ddp(self):
        H.run_distributed(H.w_cmc_forward_runs_under_ddp, world_size=2, backend="gloo")

    def test_cmc_memory_bank_stays_local_per_rank(self):
        H.run_distributed(H.w_cmc_bank_matches_reference, world_size=2, backend="gloo")

    def test_flatnce_cross_gpu_gradients_match_global(self):
        H.run_distributed(
            H.w_flatnce_gradients_match_global, world_size=2, backend="gloo"
        )

    def test_twist_diversity_uses_global_batch(self):
        H.run_distributed(
            H.w_twist_diversity_uses_global_batch, world_size=2, backend="gloo"
        )

    def test_rotnet_ddp_step_keeps_ranks_in_sync(self):
        H.run_distributed(
            H.w_rotnet_ddp_step_keeps_ranks_in_sync, world_size=2, backend="gloo"
        )

    def test_poly_view_cross_gpu_negatives_match_global(self):
        H.run_distributed(
            H.w_poly_view_crossgpu_matches_global, world_size=2, backend="gloo"
        )
