"""Small models and example loading shared by All4One tests."""

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

from torch import nn

import stable_pretraining as spt


def tiny_all4one(**kwargs: Any) -> spt.All4One:
    """Build a small real All4One model with deterministic attention.

    Args:
        **kwargs: Constructor options overriding the small test defaults;
            ``optim`` is assigned to ``model.optim`` after construction.

    Returns:
        A model with BatchNorm, an eleven-entry queue, and no attention dropout.
    """
    optim = kwargs.pop("optim", None)
    backbone = nn.Sequential(nn.Linear(6, 8), nn.BatchNorm1d(8), nn.ReLU())
    backbone.num_features = 8
    options = dict(
        encoder_name=backbone,
        projector_dims=(12, 12, 8),
        predictor_hidden_dim=12,
        queue_size=11,
        num_heads=2,
        num_layers=1,
        dropout=0,
    )
    options.update(kwargs)
    model = spt.All4One(**options)
    if optim is not None:
        model.optim = optim
    return model


def load_all4one_example() -> ModuleType:
    """Load the repository example without running its CLI entry point.

    Returns:
        Module exposing the example's configuration and experiment builders.
    """
    path = (
        Path(__file__).resolve().parents[2]
        / "benchmarks"
        / "cifar10"
        / "all4one-resnet18.py"
    )
    spec = importlib.util.spec_from_file_location("all4one_example", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
