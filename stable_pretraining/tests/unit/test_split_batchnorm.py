"""Tests for split batch normalization."""

import pytest
import torch
from torch import nn

from stable_pretraining.backbone import SplitBatchNorm

pytestmark = pytest.mark.unit


def test_split_batchnorm_train_and_eval():
    x = torch.arange(32, dtype=torch.float32).reshape(4, 2, 2, 2)
    x[1::2] = 2 * x[1::2] + 20
    layer = SplitBatchNorm(2, num_splits=2, momentum=0.25)

    references = [nn.BatchNorm2d(2, momentum=0.25) for _ in range(2)]
    expected = torch.empty_like(x)
    for split, reference in enumerate(references):
        expected[split::2] = reference(x[split::2])

    torch.testing.assert_close(layer(x), expected)
    expected_mean = torch.stack([ref.running_mean for ref in references]).mean(0)
    expected_var = torch.stack([ref.running_var for ref in references]).mean(0)
    torch.testing.assert_close(layer.running_mean, expected_mean)
    torch.testing.assert_close(layer.running_var, expected_var)

    # Evaluation accepts batches that cannot be evenly split.
    layer.eval()
    eval_x = x[:3]
    expected_eval = nn.functional.batch_norm(
        eval_x, expected_mean, expected_var, training=False, eps=layer.eps
    )
    torch.testing.assert_close(layer(eval_x), expected_eval)
    torch.testing.assert_close(layer.running_mean, expected_mean)
    torch.testing.assert_close(layer.running_var, expected_var)


def test_split_batchnorm_rejects_nondivisible_training_batch():
    layer = SplitBatchNorm(2, num_splits=2)
    with pytest.raises(ValueError, match="Batch size 3 must be divisible"):
        layer(torch.zeros(3, 2, 2, 2))


@pytest.mark.parametrize("num_splits", [0, -1, True, 1.5])
def test_split_batchnorm_requires_positive_integer_splits(num_splits):
    with pytest.raises(ValueError, match="num_splits must be a positive integer"):
        SplitBatchNorm(2, num_splits=num_splits)
