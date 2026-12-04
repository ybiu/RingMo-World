"""
Optical-flow estimation and flow-based warping.

Implements the background branch of the WG-Model:

    Eq.4   B_t = W(B_{t-1}, F_t)

where ``F_t`` is the optical-flow field between frames ``t-1`` and ``t`` and
``W`` is a flow-based (backward) warping operator.

Two flow backends are provided:

* ``farneback_flow``      -- OpenCV Farneback dense flow (primary; also the
                             method CogVideoX-Fun uses for its motion score).
* ``block_matching_flow`` -- pure-NumPy SAD block matching fallback so that
                             the pipeline runs even without OpenCV.

All functions operate on NumPy arrays with layout ``(H, W)`` for grayscale /
``(H, W, C)`` for colour, and ``(H, W, 2)`` with ``(dx, dy)`` for flow.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "to_gray",
    "farneback_flow",
    "block_matching_flow",
    "estimate_flow",
    "flow_magnitude",
    "warp",
    "bilinear_sample",
]


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def to_gray(image: np.ndarray) -> np.ndarray:
    """Convert an image to float64 grayscale in the original value range."""
    image = np.asarray(image, dtype=np.float64)
    if image.ndim == 3:
        if image.shape[-1] >= 3:
            image = image[..., :3] @ np.array([0.299, 0.587, 0.114])
        else:
            image = image[..., 0]
    return image


def _to_uint8(image: np.ndarray) -> np.ndarray:
    image = to_gray(image)
    lo, hi = float(image.min()), float(image.max())
    if hi - lo < 1e-8:
        return np.zeros(image.shape, dtype=np.uint8)
    if lo >= 0.0 and hi <= 1.0:
        image = image * 255.0
    return np.clip(image, 0, 255).astype(np.uint8)


def _box_filter(a: np.ndarray, k: int) -> np.ndarray:
    """Separable box filter of odd kernel size ``k`` using integral images."""
    if k <= 1:
        return a
    pad = k // 2
    ap = np.pad(a, pad, mode="edge")
    c = np.cumsum(np.cumsum(ap, axis=0), axis=1)
    c = np.pad(c, ((1, 0), (1, 0)), mode="constant")
    H, W = a.shape
    total = (
        c[k:k + H, k:k + W]
        - c[0:H, k:k + W]
        - c[k:k + H, 0:W]
        + c[0:H, 0:W]
    )
    return total / float(k * k)


# --------------------------------------------------------------------------- #
# optical flow backends
# --------------------------------------------------------------------------- #
def farneback_flow(
    prev: np.ndarray,
    curr: np.ndarray,
    levels: int = 4,
    winsize: int = 21,
    iterations: int = 5,
    poly_n: int = 5,
    poly_sigma: float = 1.2,
) -> np.ndarray:
    """Dense Farneback flow (dx, dy) from ``prev`` to ``curr`` using OpenCV."""
    import cv2  # local import so the module still loads without OpenCV

    p = _to_uint8(prev)
    c = _to_uint8(curr)
    flow = cv2.calcOpticalFlowFarneback(
        p, c, None,
        pyr_scale=0.5,
        levels=levels,
        winsize=winsize,
        iterations=iterations,
        poly_n=poly_n,
        poly_sigma=poly_sigma,
        flags=0,
    )
    return flow.astype(np.float64)  # (H, W, 2) as (dx, dy)


def block_matching_flow(prev: np.ndarray, curr: np.ndarray, search: int = 12, block: int = 7) -> np.ndarray:
    """Integer flow (dx, dy) via SAD block matching -- dependency-free fallback."""
    p = to_gray(prev)
    c = to_gray(curr)
    H, W = p.shape
    P = np.pad(p, search, mode="edge")

    best = np.full((H, W), np.inf)
    fx = np.zeros((H, W))
    fy = np.zeros((H, W))

    for dy in range(-search, search + 1):
        row_lo, row_hi = search + dy, search + dy + H
        for dx in range(-search, search + 1):
            shifted = P[row_lo:row_hi, search + dx: search + dx + W]
            err = _box_filter(np.abs(c - shifted), block)
            better = err < best
            if better.any():
                best[better] = err[better]
                fy[better] = dy
                fx[better] = dx

    return np.stack([fx, fy], axis=-1)  # (H, W, 2) as (dx, dy)


def estimate_flow(prev: np.ndarray, curr: np.ndarray, backend: str = "auto", **kwargs) -> np.ndarray:
    """Estimate the flow field F_t. ``backend`` in {'auto', 'farneback', 'block'}."""
    if backend == "auto":
        try:
            import cv2  # noqa: F401
            backend = "farneback"
        except Exception:
            backend = "block"
    if backend == "farneback":
        return farneback_flow(prev, curr, **kwargs)
    if backend == "block":
        return block_matching_flow(prev, curr, **{k: v for k, v in kwargs.items() if k in ("search", "block")})
    raise ValueError(f"Unknown flow backend: {backend!r}")


def flow_magnitude(flow: np.ndarray) -> np.ndarray:
    """Per-pixel displacement magnitude |F_t| with shape ``(H, W)``."""
    flow = np.asarray(flow, dtype=np.float64)
    return np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)


# --------------------------------------------------------------------------- #
# warping operator W
# --------------------------------------------------------------------------- #
def bilinear_sample(image: np.ndarray, sx: np.ndarray, sy: np.ndarray) -> np.ndarray:
    """Bilinear sampling of ``image`` at float coordinates (sx, sy), clamped."""
    image = np.asarray(image, dtype=np.float64)
    H, W = image.shape[:2]
    sx = np.clip(sx, 0, W - 1)
    sy = np.clip(sy, 0, H - 1)
    x0 = np.floor(sx).astype(np.int64)
    y0 = np.floor(sy).astype(np.int64)
    x1 = np.clip(x0 + 1, 0, W - 1)
    y1 = np.clip(y0 + 1, 0, H - 1)
    wx = sx - x0
    wy = sy - y0
    if image.ndim == 3:
        wx = wx[..., None]
        wy = wy[..., None]
    top = image[y0, x0] * (1 - wx) + image[y0, x1] * wx
    bot = image[y1, x0] * (1 - wx) + image[y1, x1] * wx
    return top * (1 - wy) + bot * wy


def warp(image: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """
    Flow-based warping operator ``W`` of Eq.4: ``B_t = W(B_{t-1}, F_t)``.

    Realized as a sampling warp ``dst(p) = src(p + F(p))``, which is the
    convention used by OpenCV's ``calcOpticalFlowFarneback``. Both flow backends
    in this module follow that convention, so ``warp(prev, estimate_flow(prev,
    curr))`` reconstructs ``curr`` up to interpolation error.
    """
    image = np.asarray(image, dtype=np.float64)
    flow = np.asarray(flow, dtype=np.float64)
    H, W = flow.shape[:2]
    ys, xs = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    return bilinear_sample(image, xs + flow[..., 0], ys + flow[..., 1])
