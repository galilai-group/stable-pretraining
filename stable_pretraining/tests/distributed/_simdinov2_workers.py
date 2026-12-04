"""Worker bodies for the SimDINOv2 multi-process tests.

They live in an importable module (not the ``test_*.py`` file) so the *spawn*
start method can pickle them by qualified name; see ``_dist_harness``.
"""

import torch
import torch.distributed as dist

from stable_pretraining.losses import SimDINOv2Loss

N_VIEWS = 2
M_PER_RANK = 16
P = 8
EPS = 0.05


def _full_features():
    """Identical on every rank: ``[N_VIEWS, 2 * M_PER_RANK, P]`` for 2 ranks."""
    generator = torch.Generator().manual_seed(0)
    feats = torch.randn(N_VIEWS, 2 * M_PER_RANK, P, generator=generator)
    return torch.nn.functional.normalize(feats, dim=-1)


def _shard(full, rank):
    return full[:, rank * M_PER_RANK : (rank + 1) * M_PER_RANK]


def _reference_rate(feats, world_size):
    """Coding rate via ``slogdet``, written out independently of the loss."""
    _, m, p = feats.shape
    scalar = p / (m * world_size * EPS)
    total = 0.0
    for view in feats:
        _, logabsdet = torch.linalg.slogdet(torch.eye(p) + scalar * view.T @ view)
        total = total + 0.5 * logabsdet
    total = total / feats.shape[0]
    return total * (p + world_size * m) / (p * world_size * m)


def w_reduce_cov_matches_full_batch(rank, world_size):
    """``reduce_cov=True`` over 2 ranks equals one process on the full batch.

    Summing the per-rank covariances while scaling by ``m * N`` reconstructs
    the full-batch rate exactly, so every rank must report the same value.
    """
    full = _full_features()
    shard = _shard(full, rank).clone().requires_grad_()

    value = SimDINOv2Loss(eps=EPS, reduce_cov=True).expansion_loss(shard)

    full_ref = full.clone().requires_grad_()
    reference = _reference_rate(full_ref, world_size=1)
    torch.testing.assert_close(value, reference, rtol=1e-5, atol=1e-5)

    # all_reduce's backward sums the identical upstream gradient from every
    # rank, so each shard gets world_size x its share; DDP's gradient
    # averaging divides that back out.
    value.backward()
    reference.backward()
    expected = world_size * _shard(full_ref.grad, rank)
    torch.testing.assert_close(shard.grad, expected, rtol=1e-4, atol=1e-6)

    gathered = [torch.zeros_like(value) for _ in range(world_size)]
    dist.all_gather(gathered, value.detach())
    torch.testing.assert_close(gathered[0], gathered[1], rtol=0, atol=0)


def w_local_cov_scales_by_world_size(rank, world_size):
    """``reduce_cov=False`` keeps per-rank covariance but still scales by ``N``.

    This is the official default: each rank estimates the rate from its own
    ``m`` samples, with ``m * N`` (the global batch) in the scaling.
    """
    shard = _shard(_full_features(), rank).clone()
    value = SimDINOv2Loss(eps=EPS, reduce_cov=False).expansion_loss(shard)
    reference = _reference_rate(shard, world_size=world_size)
    torch.testing.assert_close(value, reference, rtol=1e-5, atol=1e-5)
    assert not torch.isclose(value, _reference_rate(shard, world_size=1))


def w_full_loss_runs_and_backprops(rank, world_size):
    """The full loss (all three terms) is finite with gradients under DDP."""
    generator = torch.Generator().manual_seed(rank)
    student = torch.randn(6, M_PER_RANK, P, generator=generator).requires_grad_()
    teacher = torch.randn(2, M_PER_RANK, P, generator=generator)
    patch_mask = torch.zeros(2 * M_PER_RANK, 9, dtype=torch.bool)
    patch_mask[::2, :3] = True
    n_masked = int(patch_mask.sum())
    s_patch = torch.randn(n_masked, P, generator=generator).requires_grad_()
    t_patch = torch.randn(n_masked, P, generator=generator)

    loss, _ = SimDINOv2Loss(reduce_cov=True)(
        student, teacher, s_patch, t_patch, patch_mask
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(student.grad).all() and student.grad.abs().sum() > 0
    assert torch.isfinite(s_patch.grad).all()
