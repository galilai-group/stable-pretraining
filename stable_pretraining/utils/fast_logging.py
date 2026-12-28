"""Make ``self.log`` cheaper without changing what it logs."""

import functools

import torch


def install_fast_logging() -> None:
    """Skip a useless walk through the logged metric at every ``self.log`` call.

    Lightning calls ``metric.to(value.device)`` each time a value is logged, which
    recursively copies all attributes of the metric and takes about 0.8 ms, also when
    everything is already on that device. Only that case is skipped.
    """
    from lightning.pytorch.trainer.connectors.logger_connector.result import (
        _ResultMetric,
    )

    original = _ResultMetric.to
    if getattr(original, "_spt_fast", False):
        return

    @functools.wraps(original)
    def to(self, *args, **kwargs):
        if self.is_tensor and len(args) == 1 and not kwargs:
            state = [*self.__dict__.values(), *self._defaults.values()]
            tensors = [v for v in state if isinstance(v, torch.Tensor)]
            if all(v.device == args[0] for v in tensors):
                return self
        return original(self, *args, **kwargs)

    to._spt_fast = True
    _ResultMetric.to = to
