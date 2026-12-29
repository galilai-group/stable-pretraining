"""``RandAugment``: ``num_ops`` random augmentations per image at one fixed magnitude, from the ``torchvision`` op space."""

from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np

from .base import CPU_BLOCK_BYTES
from .geometric import _Warp, inverse_affine


_OPS = (
    "Identity",
    "ShearX",
    "ShearY",
    "TranslateX",
    "TranslateY",
    "Rotate",
    "Brightness",
    "Color",
    "Contrast",
    "Sharpness",
    "Posterize",
    "Solarize",
    "AutoContrast",
    "Equalize",
)
_GEOMETRIC = ("ShearX", "ShearY", "TranslateX", "TranslateY", "Rotate")
_FACTOR = ("Brightness", "Color", "Contrast", "Sharpness")
_SIGNED = (*_GEOMETRIC, *_FACTOR)
_GROUPS = (
    (1, 6),
    *((k, k + 1) for k in range(6, 14)),
)  # op-id ranges transformed together: geometric, then one op each


@functools.cache
def _ramp(start: float, stop: float, bins: int, k: int) -> float:
    return float(np.linspace(start, stop, bins)[k])


@dataclass(frozen=True)
class RandAugment(_Warp):
    """Apply ``num_ops`` random image augmentations from the RandAugment policy.

    Draws uniformly per image from ``Identity``, ``ShearX`` / ``ShearY``,
    ``TranslateX`` / ``TranslateY``, ``Rotate``, ``Brightness``, ``Color``
    (saturation), ``Contrast``, ``Sharpness``, ``Posterize``, ``Solarize``,
    ``AutoContrast``, and ``Equalize``.

    ``magnitude`` indexes ``num_magnitude_bins`` evenly spaced strengths, the same for every image; the signed ops
    (the geometric ones and the four factor ones) take a random sign. The strengths and the geometry (shears about the
    top-left corner, translation up to ``150 / 331`` of the side) are ``torchvision.transforms.v2.RandAugment``'s. On
    CUDA (``uint8`` or ``float32``, one or three channels) a round is two Triton launches whatever the mix of ops;
    elsewhere each op runs on only the images that drew it, with the primitives of the single-purpose ops, so it works
    on every backend they do. The pixel dtype is kept.
    """

    num_ops: int = 2
    magnitude: int = 9
    num_magnitude_bins: int = 31
    block_bytes = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.num_ops < 1:
            raise ValueError(f"num_ops must be at least 1, got {self.num_ops}")
        if not 0 <= self.magnitude < self.num_magnitude_bins:
            raise ValueError(
                f"magnitude must be in [0, {self.num_magnitude_bins}), got {self.magnitude}"
            )

    def _strength(self, name: str, hw: np.ndarray) -> np.ndarray | float:
        """The magnitude of ``name`` at ``self.magnitude``; ``hw`` is ``(m, 2)`` image sizes for the translations."""
        bins, k = self.num_magnitude_bins, self.magnitude
        if name in ("ShearX", "ShearY"):
            return _ramp(0.0, 0.3, bins, k)
        if name == "Rotate":
            return _ramp(0.0, 30.0, bins, k)
        if name in _FACTOR:
            return _ramp(0.0, 0.9, bins, k)
        if name == "Posterize":
            return float(
                8 - np.round(np.arange(bins) / ((bins - 1) / 4)).astype(int)[k]
            )
        if name == "Solarize":
            return _ramp(1.0, 0.0, bins, k)
        side = hw[:, 1] if name == "TranslateX" else hw[:, 0]
        return _ramp(0.0, 1.0, bins, k) * (150.0 / 331.0) * side

    @functools.lru_cache(maxsize=16)  # noqa: B019  (ops are frozen, hashable and few)
    def _matrices(self, h: int, w: int) -> np.ndarray:
        """Build ``(2 * len(_OPS), 3, 3)`` float32 output-to-input matrices for an ``h x w`` image.

        Row ``2 * op + negative`` holds the geometric ``op`` with positive or
        negative strength, and identity for non-geometric ops.
        """
        pick = np.arange(2 * len(_OPS))
        op, strength_sign = pick >> 1, np.where(pick & 1, -1.0, 1.0)
        hw = np.broadcast_to(np.array([h, w], np.float64), (len(pick), 2))
        strength = strength_sign * np.select(
            [op <= 2, op == 3, op == 4],
            [
                self._strength("ShearX", hw),
                self._strength("TranslateX", hw),
                self._strength("TranslateY", hw),
            ],
            self._strength("Rotate", hw),
        )
        shift = np.stack(
            (
                np.where(op == 3, np.trunc(strength), 0.0),
                np.where(op == 4, np.trunc(strength), 0.0),
            ),
            1,
        )
        shear = np.degrees(np.arctan(strength))[:, None] * np.stack(
            (op == 1, op == 2), 1
        )
        corner = np.where((op <= 2)[:, None], -hw[:, ::-1] / 2.0, 0.0)
        geometric = (op >= 1) & (op <= len(_GEOMETRIC))
        matrix = np.tile(np.eye(3, dtype=np.float32), (len(pick), 1, 1))
        matrix[geometric] = inverse_affine(
            np.where(op == 5, -strength, 0.0), shift, 1.0, shear, corner
        )[geometric]
        return matrix

    def draw(
        self, rng: np.random.Generator, shapes: np.ndarray
    ) -> dict[str, np.ndarray]:
        n, rounds = len(shapes), self.num_ops
        pick = rng.integers(0, 2 * len(_OPS), (n, rounds))
        sizes = np.asarray(shapes)
        if (sizes == sizes[:1]).all():
            matrix = self._matrices(*(int(v) for v in sizes[0]))[pick]
        else:
            matrix = np.empty((n, rounds, 3, 3), np.float32)
            for size in np.unique(sizes, axis=0):
                rows = (sizes == size).all(1)
                matrix[rows] = self._matrices(*(int(v) for v in size))[pick[rows]]
        return {
            "op": pick >> 1,
            "sign": np.where(pick & 1, -1.0, 1.0),
            "matrix": matrix,
        }

    def _meta(self, params) -> np.ndarray:
        """Pack ``(B, rounds, 8)`` float32 per-image round parameters.

        Each entry stores ``(op, factor, a, b, c, d, e, f)``: the op id, the
        ``1 +/- strength`` factor, and the first two rows of its affine matrix.
        """
        op, matrix = params["op"], params["matrix"]
        factor = 1.0 + params["sign"] * self._strength("Brightness", None)
        shape = (*op.shape, 1)
        return np.concatenate(
            (
                op.reshape(shape),
                factor.reshape(shape),
                matrix[..., :2, :].reshape(*op.shape, 6),
            ),
            -1,
        ).astype(np.float32)

    def device_arrays(self, params):
        return {"meta": self._meta(params)}

    def _apply(self, ns, sub, name: str, factor):
        """``name`` on the images ``sub``; ``factor`` is the ``1 +/- strength`` of each, for the four factor ops."""
        if name in _FACTOR:
            return getattr(ns, {"Color": "saturation"}.get(name, name.lower()))(
                sub, factor
            )
        if name == "Posterize":
            return ns.posterize(sub, int(self._strength(name, None)))
        if name == "Solarize":
            return ns.solarize(sub, self._strength(name, None))
        return getattr(ns, name.lower())(sub)

    def _run(self, ns, xs, params):
        """Execute all ``RandAugment`` rounds on ``x``.

        Uses two Triton launches per round when Triton is available; otherwise
        sorts each round by drawn op so geometric ops share one warp and each
        other op runs on a contiguous slice with one index upload per round.
        """
        if ns.fuses_randaugment(xs):
            return ns.fused_randaugment(
                xs,
                self._meta(params),
                self.interpolation,
                self.fill,
                int(self._strength("Posterize", None)),
                self._strength("Solarize", None),
            )
        cur = ns.copy(xs)
        for r in range(self.num_ops):
            op = params["op"][:, r]
            order = np.argsort(op, kind="stable")
            edge = np.searchsorted(op[order], np.arange(len(_OPS) + 1))
            factor = 1.0 + params["sign"][order, r] * self._strength("Brightness", None)
            index, factors = (
                ns.lift(order, cur),
                ns.lift(factor.astype(np.float32), cur),
            )
            for lo, hi in _GROUPS:
                start, stop = edge[lo], edge[hi]
                step = (
                    ns.block_images(cur, CPU_BLOCK_BYTES)
                    if lo == 1
                    else max(stop - start, 1)
                )
                for a in range(start, stop, step):
                    b = min(a + step, stop)
                    sub, rows = ns.take(cur, index[a:b]), order[a:b]
                    if lo == 1:
                        new = ns.warp(
                            sub,
                            params["matrix"][rows, r],
                            self.interpolation,
                            self.fill,
                            None,
                        )
                    else:
                        new = self._apply(ns, sub, _OPS[lo], factors[a:b])
                    cur = ns.put(cur, index[a:b], new, inplace=True)
        return cur
