"""Per-sample DCT downscale denominators from a transform tree.

The dataset package decodes restart-JPEG at a numeric scale. This module is the transform walk that turns a
``MultiView`` / ``RandomResizedCrop`` / ``Resize`` tree into those denominators. An opaque callable, a crop that is
not a resize, or anything else that may need the original pixels forces full resolution for the samples it covers.
"""

from __future__ import annotations

from typing import Any

import numpy as np


DCT_SCALE_DENOM: dict[str, int] = {"1/1": 1, "1/2": 2, "1/4": 4, "1/8": 8}


def _min_scale_ratios_for_node(
    node: Any, params: Any, in_shapes: np.ndarray
) -> np.ndarray:
    """Per-sample minimum ``min(src_h / out_h, src_w / out_w)`` across branches that consume the decoded image."""
    from .compiler import CompiledPipeline
    from .compose import Compose
    from .multiview import MultiView
    from .ops import Flip, RandomResizedCrop, Resize
    from .random import RandomApply, RandomChoice

    n = len(in_shapes)
    ones = np.ones(n, dtype=np.float64)
    if node is None:
        return ones
    if isinstance(node, CompiledPipeline):
        return _min_scale_ratios_for_node(node.transform, params, in_shapes)
    if isinstance(node, RandomResizedCrop):
        out_h, out_w = node._out_hw()
        boxes = np.asarray(params["box"], dtype=np.float64)
        crop_h = np.maximum(boxes[:, 2] - boxes[:, 0], 0.0)
        crop_w = np.maximum(boxes[:, 3] - boxes[:, 1], 0.0)
        return np.minimum(crop_h / float(out_h), crop_w / float(out_w))
    if isinstance(node, Resize):
        out = node.out_shape({}, np.rint(in_shapes).astype(np.int64))
        return np.minimum(in_shapes[:, 0] / out[:, 0], in_shapes[:, 1] / out[:, 1])
    if isinstance(node, MultiView):
        branch_params = params["branches"]
        ratios = np.full(n, np.inf, dtype=np.float64)
        for br, bp in zip(node.branches, branch_params):
            ratios = np.minimum(ratios, _min_scale_ratios_for_node(br, bp, in_shapes))
        return np.where(np.isfinite(ratios), ratios, 1.0)
    if isinstance(node, RandomApply):
        inner_ratios = _min_scale_ratios_for_node(node.op, params["inner"], in_shapes)
        return np.where(np.asarray(params["apply"], dtype=bool), inner_ratios, 1.0)
    if isinstance(node, RandomChoice):
        choice = np.asarray(params["choice"], dtype=np.int64)
        out = np.ones(n, dtype=np.float64)
        for k, (sub, sp) in enumerate(zip(node.ops, params["inner"])):
            sel = choice == k
            if np.any(sel):
                sub_r = _min_scale_ratios_for_node(sub, sp, in_shapes)
                out[sel] = sub_r[sel]
        return out
    if isinstance(node, Compose):
        for op, p in zip(node.ops, params):
            if isinstance(op, (RandomResizedCrop, Resize, MultiView)):
                return _min_scale_ratios_for_node(op, p, in_shapes)
            if isinstance(op, (Flip,)) or getattr(op, "pointwise", False):
                continue
            if isinstance(op, (RandomApply, RandomChoice)):
                return _min_scale_ratios_for_node(op, p, in_shapes)
            # A crop that is not a resize, or an opaque callable, needs the original pixels.
            return ones
        return ones
    return ones


def select_dct_scales(chain: Any, params: Any, full_shapes: np.ndarray) -> np.ndarray:
    """Per-sample safe DCT downscale denominators ``(B,)`` in ``{1, 2, 4, 8}`` for ``dct_scale='auto'``."""
    shapes = np.atleast_2d(np.asarray(full_shapes, dtype=np.float64))
    ratios = _min_scale_ratios_for_node(chain, params, shapes)
    return np.where(
        ratios >= 8.0, 8, np.where(ratios >= 4.0, 4, np.where(ratios >= 2.0, 2, 1))
    ).astype(np.int32)
