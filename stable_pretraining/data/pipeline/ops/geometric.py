"""Geometric augmentations: rotation, affine and perspective warps of the image plane.

All three draw a ``(3, 3)`` matrix per sample that maps output pixel coordinates to input ones (pixel-centre units,
origin at the image centre) and share one batched resampler: one Triton kernel on CUDA,
``torch.nn.functional.grid_sample`` elsewhere and an explicit gather on JAX. Pixels that land outside the image take
``fill``, a fraction of the full pixel range (see :mod:`.augment`). ``interpolation`` is ``"bilinear"`` or ``"nearest"``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .augment import _ImageOp, apply_to, pair, probability, unit_fraction


def inverse_affine(angle, translate, scale, shear, center=(0.0, 0.0)) -> np.ndarray:
    """Build ``(n, 3, 3)`` output-to-input inverse affine matrices.

    Matches ``torchvision.transforms.v2.functional.affine``: rotates by
    ``angle`` degrees clockwise, shears by ``shear = (x, y)`` degrees, scales by
    ``scale``, and translates by ``translate`` pixels about ``center``.
    Arguments may be ``(n,)`` or broadcastable.
    """
    rot = np.radians(np.asarray(angle, dtype=np.float64))
    n = rot.shape[0]
    sx, sy = np.radians(np.broadcast_to(shear, (n, 2)).astype(np.float64).T)
    tx, ty = np.broadcast_to(translate, (n, 2)).astype(np.float64).T
    cx, cy = np.broadcast_to(center, (n, 2)).astype(np.float64).T
    a = np.cos(rot - sy) / np.cos(sy)
    b = -np.cos(rot - sy) * np.tan(sx) / np.cos(sy) - np.sin(rot)
    c = np.sin(rot - sy) / np.cos(sy)
    d = -np.sin(rot - sy) * np.tan(sx) / np.cos(sy) + np.cos(rot)
    scale = np.asarray(scale, dtype=np.float64)
    m = np.zeros((n, 3, 3))
    m[:, 0, 0], m[:, 0, 1], m[:, 1, 0], m[:, 1, 1], m[:, 2, 2] = (
        d / scale,
        -b / scale,
        -c / scale,
        a / scale,
        1.0,
    )
    m[:, 0, 2] = m[:, 0, 0] * (-cx - tx) + m[:, 0, 1] * (-cy - ty) + cx
    m[:, 1, 2] = m[:, 1, 0] * (-cx - tx) + m[:, 1, 1] * (-cy - ty) + cy
    return m


@dataclass(frozen=True)
class _Warp(_ImageOp):
    """Shared fields and execution of the warps; subclasses draw ``on`` and ``matrix``."""

    interpolation: str = field(default="bilinear", kw_only=True)
    fill: float | tuple[float, ...] = field(default=0, kw_only=True)
    projective = False

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.interpolation not in ("bilinear", "nearest"):
            raise ValueError(
                f"interpolation must be 'bilinear' or 'nearest', got {self.interpolation!r}"
            )
        object.__setattr__(self, "fill", unit_fraction(self.fill, "fill"))

    def _channel_values(self):
        return self.fill

    def _run(self, ns, xs, params):
        matrix = params["matrix"]
        return apply_to(
            ns,
            xs,
            params["on"],
            lambda sub, rows: ns.warp(
                sub,
                matrix if rows is None else matrix[rows],
                self.interpolation,
                self.fill,
                "matrix" if rows is None else None,
                self.projective,
            ),
        )


@dataclass(frozen=True)
class RandomRotation(_Warp):
    """Rotate about the image center by an angle drawn from ``degrees`` with probability ``p``.

    Positive angles rotate counter-clockwise. ``degrees`` is a scalar ``d``
    for ``(-d, d)`` or a ``(min, max)`` pair.
    """

    degrees: float | tuple[float, float]
    p: float = field(default=1.0, kw_only=True)

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(
            self, "degrees", pair(self.degrees, "degrees", symmetric=True)
        )
        object.__setattr__(self, "p", probability(self.p))

    def draw(
        self, rng: np.random.Generator, shapes: np.ndarray
    ) -> dict[str, np.ndarray]:
        n = len(shapes)
        on = rng.random(n) < self.p
        angle = np.where(on, rng.uniform(*self.degrees, n), 0.0)
        return {
            "on": on,
            "angle": angle,
            "matrix": inverse_affine(-angle, 0.0, 1.0, 0.0).astype(np.float32),
        }


@dataclass(frozen=True)
class RandomAffine(_Warp):
    """Rotate, translate, scale and shear about the image centre, with probability ``p``.

    ``degrees`` is as in :class:`RandomRotation` (but positive is clockwise, as ``torchvision``'s affine). ``translate``
    is the maximum shift as a fraction of ``(width, height)``, ``scale`` a ``(min, max)`` zoom, and ``shear`` a number
    ``s`` for an x-shear in ``(-s, s)`` degrees, a ``(min, max)`` x-shear, or ``(x_min, x_max, y_min, y_max)``.
    """

    degrees: float | tuple[float, float]
    translate: tuple[float, float] | None = None
    scale: tuple[float, float] | None = None
    shear: float | tuple[float, ...] | None = None
    p: float = field(default=1.0, kw_only=True)

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(
            self, "degrees", pair(self.degrees, "degrees", symmetric=True)
        )
        object.__setattr__(self, "p", probability(self.p))
        if self.translate is not None:
            translate = tuple(float(t) for t in self.translate)
            if len(translate) != 2 or not all(0.0 <= t <= 1.0 for t in translate):
                raise ValueError(
                    f"translate must be two fractions in [0, 1], got {self.translate!r}"
                )
            object.__setattr__(self, "translate", translate)
        if self.scale is not None:
            scale = pair(self.scale, "scale")
            if scale[0] <= 0:
                raise ValueError(f"scale must be positive, got {self.scale!r}")
            object.__setattr__(self, "scale", scale)
        if self.shear is not None:
            shear = (
                pair(self.shear, "shear", symmetric=True)
                if np.ndim(self.shear) == 0 or len(self.shear) == 2
                else tuple(float(s) for s in self.shear)
            )
            if len(shear) not in (2, 4) or (
                len(shear) == 4 and not (shear[0] <= shear[1] and shear[2] <= shear[3])
            ):
                raise ValueError(
                    f"shear must be a number, (min, max) or (x_min, x_max, y_min, y_max), got {self.shear!r}"
                )
            object.__setattr__(self, "shear", shear)

    def draw(
        self, rng: np.random.Generator, shapes: np.ndarray
    ) -> dict[str, np.ndarray]:
        n = len(shapes)
        on = rng.random(n) < self.p
        angle = np.where(on, rng.uniform(*self.degrees, n), 0.0)
        reach = (
            np.zeros((n, 2))
            if self.translate is None
            else shapes[:, ::-1] * np.asarray(self.translate)
        )
        shift = np.where(
            on[:, None], np.round(rng.uniform(-1.0, 1.0, (n, 2)) * reach), 0.0
        )
        zoom = np.where(
            on, 1.0 if self.scale is None else rng.uniform(*self.scale, n), 1.0
        )
        shear = np.zeros((n, 2))
        if self.shear is not None:
            shear[:, 0] = rng.uniform(self.shear[0], self.shear[1], n)
            if len(self.shear) == 4:
                shear[:, 1] = rng.uniform(self.shear[2], self.shear[3], n)
        shear = np.where(on[:, None], shear, 0.0)
        matrix = inverse_affine(angle, shift, zoom, shear).astype(np.float32)
        return {
            "on": on,
            "angle": angle,
            "translate": shift,
            "scale": zoom,
            "shear": shear,
            "matrix": matrix,
        }


@dataclass(frozen=True)
class RandomPerspective(_Warp):
    """Apply a random projective warp with probability ``p``.

    Moves the four corners inward by up to ``distortion_scale`` of half the
    side (matching ``torchvision``'s corner sampling).
    """

    distortion_scale: float = 0.5
    p: float = 0.5
    projective = True

    def __post_init__(self) -> None:
        super().__post_init__()
        if not 0.0 <= self.distortion_scale <= 1.0:
            raise ValueError(
                f"distortion_scale must be in [0, 1], got {self.distortion_scale}"
            )
        object.__setattr__(self, "p", probability(self.p))

    def draw(
        self, rng: np.random.Generator, shapes: np.ndarray
    ) -> dict[str, np.ndarray]:
        n = len(shapes)
        h, w = shapes[:, 0], shapes[:, 1]
        on = rng.random(n) < self.p
        bh, bw = (
            (self.distortion_scale * (h // 2)).astype(np.int64) + 1,
            (self.distortion_scale * (w // 2)).astype(np.int64) + 1,
        )
        left, top = rng.integers(0, bw, n), rng.integers(0, bh, n)
        right, bottom = rng.integers(w - bw, w), rng.integers(h - bh, h)
        ends = np.stack(
            (
                np.stack((left, top), 1),
                np.stack((right, top), 1),
                np.stack((right, bottom), 1),
                np.stack((left, bottom), 1),
            ),
            1,
        ).astype(np.float64)
        zero, wide, tall = (
            np.zeros(n),
            (w - 1).astype(np.float64),
            (h - 1).astype(np.float64),
        )
        starts = np.stack(
            (
                np.stack((zero, zero), 1),
                np.stack((wide, zero), 1),
                np.stack((wide, tall), 1),
                np.stack((zero, tall), 1),
            ),
            1,
        )
        ends = np.where(on[:, None, None], ends, starts)
        matrix = _projective(starts, ends, h, w).astype(np.float32)
        return {"on": on, "endpoints": ends.reshape(n, 8), "matrix": matrix}


def _projective(
    starts: np.ndarray, ends: np.ndarray, h: np.ndarray, w: np.ndarray
) -> np.ndarray:
    """Solve ``(n, 3, 3)`` output-to-input homographies mapping ``ends`` to ``starts``.

    Solves the 8 coefficients in top-left pixel coordinates (matching
    ``torchvision.transforms.v2.functional.perspective``, whose sampling grid
    sits at half-pixel offsets) and conjugates into the image-center frame.
    """
    n = len(starts)
    a = np.zeros((n, 8, 8))
    for k in range(4):
        (px, py), (qx, qy) = ends[:, k].T, starts[:, k].T
        a[:, 2 * k, :] = np.stack(
            (
                px,
                py,
                np.ones(n),
                np.zeros(n),
                np.zeros(n),
                np.zeros(n),
                -qx * px,
                -qx * py,
            ),
            1,
        )
        a[:, 2 * k + 1, :] = np.stack(
            (
                np.zeros(n),
                np.zeros(n),
                np.zeros(n),
                px,
                py,
                np.ones(n),
                -qy * px,
                -qy * py,
            ),
            1,
        )
    coef = np.linalg.solve(a, starts.reshape(n, 8, 1))[..., 0]
    homography = np.concatenate((coef, np.ones((n, 1))), 1).reshape(n, 3, 3)
    to_corner = np.tile(np.eye(3), (n, 1, 1))
    to_corner[:, 0, 2], to_corner[:, 1, 2] = w / 2.0, h / 2.0
    to_centre = np.tile(np.eye(3), (n, 1, 1))
    to_centre[:, 0, 2], to_centre[:, 1, 2] = -w / 2.0, -h / 2.0
    return to_centre @ homography @ to_corner
