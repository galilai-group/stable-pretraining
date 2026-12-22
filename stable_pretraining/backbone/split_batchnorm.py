"""Split Batch Normalization for self-supervised learning.

This module provides batch normalization that computes statistics
independently across equally sized splits of the input batch.
"""

import torch
import torch.nn as nn


class SplitBatchNorm(nn.BatchNorm2d):
    """Batch normalization with independent statistics for batch splits.

    During training, divides the input batch into equally sized splits
    and normalizes each split using its own batch statistics. Running
    statistics are averaged across splits for use during evaluation.

    During evaluation, applies standard BatchNorm2d using the
    accumulated running statistics.

    Parameters
    ----------
    num_features : int
        Number of input channels.
    num_splits : int, default=8
        Number of equally sized batch splits.
    **kwargs
        Additional arguments passed to nn.BatchNorm2d.

    Raises:
    ------
    ValueError
        If num_splits is not a positive integer, the training batch size
        is not divisible by num_splits, or unsupported BatchNorm2d
        options are requested.

    Notes:
    -----
    Input and output tensors have shape (N, C, H, W).
    This implementation requires affine=True and track_running_stats=True.
    """

    def __init__(self, num_features: int, num_splits: int = 8, **kwargs):
        if (
            not isinstance(num_splits, int)
            or isinstance(num_splits, bool)
            or num_splits <= 0
        ):
            raise ValueError("num_splits must be a positive integer")
        super().__init__(num_features, **kwargs)
        if not self.affine or not self.track_running_stats or self.momentum is None:
            raise ValueError(
                "SplitBatchNorm requires affine=True, track_running_stats=True "
                "and a float momentum"
            )
        self.num_splits = num_splits

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Normalize each batch split independently during training.

        Sample ``i`` belongs to split ``i % num_splits``.
        """
        if not self.training:
            return super().forward(input)

        n, c, h, w = input.shape
        if n % self.num_splits != 0:
            raise ValueError(
                f"Batch size {n} must be divisible by num_splits={self.num_splits}"
            )

        # (n // s, s, c, h, w): statistics over samples and pixels of each split
        dtype = torch.promote_types(input.dtype, torch.float32)
        x = input.to(dtype).reshape(n // self.num_splits, self.num_splits, c, h, w)
        mean = x.mean(dim=(0, 3, 4))
        var = x.var(dim=(0, 3, 4), unbiased=False)
        scale = self.weight.to(dtype) * torch.rsqrt(var + self.eps)
        shift = self.bias.to(dtype) - mean * scale
        output = x * scale[None, :, :, None, None] + shift[None, :, :, None, None]

        with torch.no_grad():
            count = x.numel() // (self.num_splits * c)
            unbiased_var = var * count / max(count - 1, 1)
            self.running_mean.lerp_(mean.mean(dim=0), self.momentum)
            self.running_var.lerp_(unbiased_var.mean(dim=0), self.momentum)
            self.num_batches_tracked.add_(1)

        return output.reshape(n, c, h, w).to(input.dtype)
