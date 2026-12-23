"""Batch-parsing helpers shared by several methods' forward functions."""

from __future__ import annotations

from typing import Sequence

import torch.nn as nn

from stable_pretraining.backbone import BatchNorm1dNoBias

__all__ = ["_build_projector", "_get_views_by_prefix", "_get_views_list"]


def _get_views_list(batch: dict):
    """Convert multi-view batch to list of views."""
    if "views" in batch:
        return batch["views"]
    elif "image" not in batch:
        # Dict of named views - convert to list. Non-dict entries are metadata
        # such as the ``batch_idx`` that ``Module.training_step`` injects.
        return [v for v in batch.values() if isinstance(v, dict)]
    else:
        # Single view, return None as sentinel
        return None


def _get_views_by_prefix(
    batch: dict, global_prefix: str = "global", local_prefix: str = "local"
):
    """Separate views by key prefix into global and local views.

    Args:
        batch: Input batch, either:
            - {"views": {"global_1": ..., "local_1": ...}}
            - {"global_1": ..., "local_1": ...} (direct dict)
            - {"image": ...} (single view, returns (None, None))
        global_prefix: Prefix for global view keys (default: "global")
        local_prefix: Prefix for local view keys (default: "local")

    Returns:
        Tuple of (global_views_list, local_views_list, all_views_list), or (None, None, None) for single view.

    Raises:
        ValueError: If views are in list format or if no keys with global_prefix are found
    """
    # Get views dict
    if "views" in batch:
        views_data = batch["views"]
        if isinstance(views_data, list):
            raise ValueError(
                f"Expected dict of named views with '{global_prefix}' and '{local_prefix}' key prefixes, "
                f"but got a list of {len(views_data)} views. "
                "Please use MultiViewTransform with a dict of named views "
                f"(e.g., {{'{global_prefix}_1': ..., '{global_prefix}_2': ..., '{local_prefix}_1': ...}})."
            )
        views_dict = views_data
    elif "image" not in batch:
        # Direct dict of named views
        views_dict = batch
    else:
        # Single view
        return None, None, None

    # Separate views by prefix
    global_views = []
    local_views = []

    for key, view in views_dict.items():
        if key.startswith(global_prefix):
            global_views.append(view)
        elif key.startswith(local_prefix):
            local_views.append(view)

    # Validate that global views exist
    if len(global_views) == 0:
        raise ValueError(
            f"No views with '{global_prefix}' prefix found in keys: {list(views_dict.keys())}. "
            f"Please ensure keys contain '{global_prefix}' (e.g., '{global_prefix}_1', '{global_prefix}_2')."
        )

    all_views = global_views + local_views
    return global_views, local_views, all_views


def _build_projector(
    in_dim: int,
    hidden_dims: Sequence[int],
    final_bn_no_bias: bool = True,
) -> nn.Module:
    """Standard SimCLR projector: Linear -> BN -> ReLU -> ... -> Linear -> BN(no bias).

    :param in_dim: Backbone output dimension
    :param hidden_dims: Sequence of hidden + output dimensions, e.g. (2048, 2048, 128)
    :param final_bn_no_bias: Use ``BatchNorm1dNoBias`` on the final layer (SimCLR original)
    """
    if len(hidden_dims) < 1:
        raise ValueError("hidden_dims must contain at least one entry (the output dim)")
    layers = []
    prev = in_dim
    for i, dim in enumerate(hidden_dims):
        is_last = i == len(hidden_dims) - 1
        layers.append(nn.Linear(prev, dim, bias=False))
        if is_last:
            layers.append(
                BatchNorm1dNoBias(dim) if final_bn_no_bias else nn.BatchNorm1d(dim)
            )
        else:
            layers.append(nn.BatchNorm1d(dim))
            layers.append(nn.ReLU(inplace=True))
        prev = dim
    return nn.Sequential(*layers)


def _byol_mlp(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Module:
    """2-layer Linear-BN-ReLU-Linear MLP used for projector and predictor."""
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.BatchNorm1d(hidden_dim),
        nn.ReLU(inplace=True),
        nn.Linear(hidden_dim, out_dim),
    )


def _projector(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.ReLU(inplace=True),
        nn.Linear(hidden_dim, out_dim),
    )


def _two_views_or_list(view1, view2=None, *more_views, label=None) -> dict:
    """Tensor-call packer: like :func:`~stable_pretraining.methods.two_views`, also taking a list.

    ``model([v1, v2, v3])`` packs like ``model(v1, v2, v3)``; a one-element list
    is a single view (embedding only).
    """
    from ._base import two_views

    if isinstance(view1, (list, tuple)):
        if view2 is not None or more_views:
            raise ValueError("pass either a list of views or separate views, not both")
        return two_views(*view1, label=label)
    return two_views(view1, view2, *more_views, label=label)


# Same rule as ``two_views`` (set here: ``_base`` is imported lazily in this module).
# Only a one-view list embeds; an empty list goes on to the forward function's
# error message.
_two_views_or_list.trains_when = lambda view1, view2=None, *more_views, label=None: (
    len(view1) != 1 if isinstance(view1, (list, tuple)) else view2 is not None
)
