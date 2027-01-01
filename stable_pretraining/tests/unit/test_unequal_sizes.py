"""Compare building blocks with slow, simple versions, for many different sizes.

Two dimensions that happen to have the same size (batch and features, height and
width, ...) can hide a mix-up, so every test here also uses sizes that differ.
"""

import random
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from stable_pretraining.backbone import IJEPAMasking, MultiBlockMasking, PatchMasking
from stable_pretraining.backbone.patch_masking import patchify, unpatchify
from stable_pretraining.backbone.pos_embed import (
    get_2d_sincos_pos_embed,
    interpolate_pos_embed,
)
from stable_pretraining.callbacks import OnlineKNN
from stable_pretraining.callbacks.queues import OrderedQueue, UnsortedQueue
from stable_pretraining.losses import MAELoss
from stable_pretraining.utils.distance_metrics import compute_pairwise_distances_chunked

pytestmark = pytest.mark.unit

GRIDS = [(6, 6), (4, 9), (9, 4), (8, 14)]


@pytest.mark.parametrize(
    "shape, patch, grid",
    [
        ((2, 3, 32, 32), (8, 8), (4, 4)),
        ((2, 3, 32, 48), (8, 8), (4, 6)),
        ((2, 3, 32, 48), (8, 16), (4, 3)),
        ((2, 6, 16, 32), (2, 8, 8), (3, 2, 4)),
    ],
)
def test_patchify_and_back(shape, patch, grid):
    images = torch.randn(shape)
    torch.testing.assert_close(
        unpatchify(patchify(images, patch), patch, grid), images, rtol=0, atol=0
    )


def test_patches_go_row_by_row():
    patches = patchify(torch.arange(24.0).view(1, 4, 6), (2, 3))
    assert patches[0, 1].tolist() == [3, 4, 5, 9, 10, 11]


@pytest.mark.parametrize("size", [(32, 32), (32, 48), (48, 16)])
def test_mae_loss_is_zero_only_for_the_right_patches(size):
    images = torch.randn(2, 3, *size)
    loss = MAELoss(patch_size=8, patch_normalize=False)
    target = loss.patchify(images)
    mask = torch.ones(target.shape[:2])
    assert loss(target, images, mask) == 0
    assert loss(target.roll(1, 1), images, mask) > 0.1


@pytest.mark.parametrize("grid", GRIDS)
@pytest.mark.parametrize(
    "masking",
    [
        PatchMasking(),
        PatchMasking(block_size=2),
        PatchMasking(crop_ratio=1.0),
        PatchMasking(block_size=3, crop_ratio=0.5, mask_ratio=0.6),
        MultiBlockMasking(),
    ],
    ids=["random", "block", "crop", "mixed", "multi_block"],
)
def test_mask_describes_the_visible_patches(masking, grid):
    patches = grid[0] * grid[1]
    x = torch.arange(3.0 * patches).view(3, patches, 1).expand(-1, -1, 2)
    for seed in range(10):
        torch.manual_seed(seed)
        random.seed(seed)
        out = masking.train()(x, *grid)
        kept = out.ids_keep
        assert all(len(set(row)) == len(row) for row in kept.tolist())
        torch.testing.assert_close(out.visible[..., 0], x[..., 0].gather(1, kept))
        expected = torch.ones(3, patches).scatter(1, kept, 0.0)
        torch.testing.assert_close(out.mask, expected)


@pytest.mark.parametrize("grid", GRIDS)
def test_ijepa_targets_are_rectangles_outside_the_context(grid):
    patches = grid[0] * grid[1]
    for seed in range(10):
        torch.manual_seed(seed)
        out = IJEPAMasking().train()(torch.zeros(3, patches, 2), *grid)
        targets = torch.stack(out.target_block_masks).any(0)
        torch.testing.assert_close(out.mask, targets.float())
        assert out.target_idx[0].tolist() == targets[0].nonzero()[:, 0].tolist()
        for sample, context in enumerate(out.context_idx):
            assert not targets[sample, context].any()
        for block in out.target_block_masks:
            block = block[0].view(grid)
            assert block.sum() == block.any(0).sum() * block.any(1).sum()


def test_2d_position_embedding_on_a_wide_grid():
    """The first half encodes the row, the second half the column."""
    embed = get_2d_sincos_pos_embed(16, (3, 5)).view(3, 5, 16)
    assert torch.allclose(embed[:, :1, :8], embed[..., :8])
    assert torch.allclose(embed[:1, :, 8:], embed[..., 8:])
    assert len(embed.flatten(0, 1).unique(dim=0)) == 15


def test_interpolated_positions_keep_rows_and_columns():
    rows, columns = torch.meshgrid(torch.arange(4.0), torch.arange(7.0), indexing="ij")
    positions = torch.stack([rows, columns], -1).view(1, 28, 2)
    prefix = torch.full((1, 2, 2), 99.0)
    out = interpolate_pos_embed(
        torch.cat([prefix, positions], 1), (4, 7), (8, 14), 2, mode="bilinear"
    )
    torch.testing.assert_close(out[:, :2], prefix)
    grid = out[0, 2:].view(8, 14, 2)
    torch.testing.assert_close(grid[..., 0], grid[:, :1, 0].expand(8, 14))
    torch.testing.assert_close(grid[..., 1], grid[:1, :, 1].expand(8, 14))
    assert (grid[1:, 0, 0] >= grid[:-1, 0, 0]).all() and grid[-1, 0, 0] > grid[0, 0, 0]


_DISTANCES = {
    "euclidean": lambda a, b: (a - b).norm(),
    "squared_euclidean": lambda a, b: (a - b).square().sum(),
    "cosine": lambda a, b: 1 - F.cosine_similarity(a, b, dim=0),
    "manhattan": lambda a, b: (a - b).abs().sum(),
}


@pytest.mark.parametrize("queries", [1, 3, 5, 8])
@pytest.mark.parametrize("metric", _DISTANCES)
def test_distances_match_a_double_loop(metric, queries):
    x = torch.randn(5, 3, dtype=torch.float64)
    y = torch.randn(queries, 3, dtype=torch.float64)
    expected = torch.stack(
        [torch.stack([_DISTANCES[metric](a, b) for b in y]) for a in x]
    )
    for chunk_size in (-1, 1, 2, 3, 100):
        actual = compute_pairwise_distances_chunked(x, y, metric, chunk_size)
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("queue", [OrderedQueue, UnsortedQueue])
@pytest.mark.parametrize("seed", range(30))
def test_queue_matches_a_list(queue, seed):
    """Batches smaller than, equal to and larger than the queue, in any sequence."""
    rng = random.Random(seed)
    length = rng.randint(1, 9)
    module, expected, count = queue(length), [], 0
    for _ in range(12):
        size = rng.randint(1, 12)
        items = torch.arange(count, count + size)
        count += size
        module.append(items[:, None].float().expand(-1, 2))
        expected = (expected + items.tolist())[-length:]
        actual = module.get()[:, 0].tolist()
        assert (actual if queue is OrderedQueue else sorted(actual)) == expected


@pytest.mark.parametrize("queued, queries, classes", [(5, 5, 5), (9, 4, 3), (4, 7, 6)])
@pytest.mark.parametrize("chunk_size", [-1, 3])
def test_knn_votes_match_a_loop(queued, queries, classes, chunk_size):
    k, temperature = 3, 0.07
    bank, x = torch.randn(queued, 6), torch.randn(queries, 6)
    labels = torch.randint(0, classes, (queued,))
    knn = OnlineKNN(
        name="knn",
        input="x",
        target="y",
        queue_length=queued,
        metrics={},
        k=k,
        temperature=temperature,
        chunk_size=chunk_size,
        num_classes=classes,
    )
    expected = torch.zeros(queries, classes)
    for i, query in enumerate(x):
        distances = [(query - item).norm().item() for item in bank]
        for j in sorted(range(queued), key=distances.__getitem__)[:k]:
            expected[i, labels[j]] += 1 / (distances[j] + temperature)
    actual = knn._compute_knn_predictions(x, bank, labels)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


def test_lidar_and_rankme_count_the_used_dimensions():
    """Features that use ``r`` of 12 dimensions equally have rank ``r``."""
    from stable_pretraining.callbacks import LiDAR, RankMe

    for rank in (1, 3, 8):
        # 32 classes centered on +- the axes, with two close samples each.
        centers = torch.zeros(32, 12)
        centers[torch.arange(32), torch.arange(32) // 2 % rank] = 1.0
        centers[1::2] *= -1
        noise = 0.01 * torch.randn(32, 12)
        features = torch.stack([centers + noise, centers - noise], 1).flatten(0, 1)

        lidar = LiDAR("lidar", "x", 64, 12, n_classes=32, samples_per_class=2)
        assert lidar._compute_lidar(features)["lidar"] == pytest.approx(rank, rel=0.15)

        logged = {}
        rankme = RankMe("rankme", "x", 64, 12)
        rankme._target_queue = SimpleNamespace(data=centers)
        module = SimpleNamespace(log=lambda name, value: logged.update({name: value}))
        rankme.on_validation_batch_end(
            SimpleNamespace(global_rank=0), module, {}, {}, batch_idx=0
        )
        assert logged["rankme"] == pytest.approx(rank, rel=0.15)
