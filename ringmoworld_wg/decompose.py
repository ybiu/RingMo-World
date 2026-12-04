"""
Object-background decoupling, target motion state, and position encoding.

    Eq.3   V_t = B_t * (1 - M_t) + O_t * M_t
    Eq.5   O_t = G(z, P_t, S_t)
    Eq.6   S_t = f(S_{t-1}) + eps_t
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

__all__ = [
    "make_soft_mask",
    "decompose_frame",
    "compose_frame",
    "TargetMotionState",
    "sinusoidal_position_encoding",
]


def make_soft_mask(shape, boxes=None, feather: int = 3) -> np.ndarray:
    """
    Build a target mask ``M_t`` in [0, 1] from axis-aligned boxes.

    ``boxes`` is an iterable of ``(x0, y0, x1, y1)`` in pixels. A cosine feather
    of width ``feather`` softens the boundary, matching the continuous
    ``M_t in [0, 1]`` of Eq.3.
    """
    H, W = shape[:2]
    mask = np.zeros((H, W), dtype=np.float64)
    if boxes is None:
        return mask
    for (x0, y0, x1, y1) in boxes:
        mask[max(0, y0):y1, max(0, x0):x1] = 1.0
    if feather and feather > 1:
        k = np.hanning(2 * feather + 1)
        k /= k.sum()
        axis0 = k.reshape(-1, 1)
        axis1 = k.reshape(1, -1)
        mask = _conv2d_sep(mask, axis0, axis1)
        mask = np.clip(mask, 0.0, 1.0)
    return mask


def _conv2d_sep(a: np.ndarray, k0: np.ndarray, k1: np.ndarray) -> np.ndarray:
    pad0 = k0.shape[0] // 2
    pad1 = k1.shape[1] // 2
    ap = np.pad(a, ((pad0, pad0), (pad1, pad1)), mode="edge")
    out = np.zeros_like(a)
    for i in range(k0.shape[0]):
        for j in range(k1.shape[1]):
            w = float(k0[i, 0] * k1[0, j])
            out += w * ap[i:i + a.shape[0], j:j + a.shape[1]]
    return out


def decompose_frame(V_t: np.ndarray, M_t: np.ndarray):
    """
    Eq.3 frame decomposition.

    Given a frame ``V_t`` and its target mask ``M_t``, return the background
    layer ``B_t`` and the target layer ``O_t``::

        O_t = V_t * M_t
        B_t = V_t * (1 - M_t)

    so that ``compose_frame(B_t, O_t, M_t) == V_t`` exactly.
    """
    V_t = np.asarray(V_t, dtype=np.float64)
    M_t = np.asarray(M_t, dtype=np.float64)
    if M_t.ndim == 2 and V_t.ndim == 3:
        M_t = M_t[..., None]
    O_t = V_t * M_t
    B_t = V_t * (1.0 - M_t)
    return B_t, O_t


def compose_frame(B_t: np.ndarray, O_t: np.ndarray, M_t: np.ndarray) -> np.ndarray:
    """Inverse of Eq.3: recompose ``V_t`` from background and target layers."""
    B_t = np.asarray(B_t, dtype=np.float64)
    O_t = np.asarray(O_t, dtype=np.float64)
    M_t = np.asarray(M_t, dtype=np.float64)
    if M_t.ndim == 2 and B_t.ndim == 3:
        M_t = M_t[..., None]
    return B_t * (1.0 - M_t) + O_t * M_t


@dataclass
class TargetMotionState:
    """
    Motion state ``S_t = (p, v, a)`` with a constant-acceleration transition.

    Eq.6  ``S_t = f(S_{t-1}) + eps_t`` with

        p_t = p_{t-1} + v_{t-1} + 0.5 * a_{t-1}
        v_t = v_{t-1} + a_{t-1}
        a_t = a_{t-1}

    and Gaussian perturbation ``eps_t``.
    """

    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    dt: float = 1.0

    @classmethod
    def zeros(cls, dim: int = 2, dt: float = 1.0) -> "TargetMotionState":
        z = np.zeros(dim, dtype=np.float64)
        return cls(z.copy(), z.copy(), z.copy(), dt=dt)

    def step(self, eps: Optional[np.ndarray] = None, rng: Optional[np.random.Generator] = None) -> "TargetMotionState":
        """One transition ``f`` plus optional perturbation ``eps_t``."""
        dt = self.dt
        new_p = self.position + self.velocity * dt + 0.5 * self.acceleration * dt * dt
        new_v = self.velocity + self.acceleration * dt
        new_a = self.acceleration.copy()
        if eps is None and rng is not None:
            eps = rng.normal(0.0, 1e-3, size=self.position.shape)
        if eps is not None:
            new_p = new_p + np.asarray(eps, dtype=np.float64)
        return TargetMotionState(new_p, new_v, new_a, dt=dt)

    def as_vector(self) -> np.ndarray:
        return np.concatenate([self.position, self.velocity, self.acceleration])


def sinusoidal_position_encoding(positions, num_frequencies: int = 6, dim: int = 4) -> np.ndarray:
    """
    NeRF-style position encoding ``P_t`` for Eq.5: ``gamma(p) = [sin(2^k p), cos(2^k p)]``.

    ``positions``: ``(N, d)``. Returns ``(N, d * 2 * num_frequencies)``.
    """
    p = np.asarray(positions, dtype=np.float64).reshape(-1, dim)
    freqs = 2.0 ** np.arange(num_frequencies, dtype=np.float64)
    scaled = p[:, :, None] * freqs[None, None, :]          # (N, d, F)
    return np.concatenate([np.sin(scaled), np.cos(scaled)], axis=-1).reshape(p.shape[0], -1)
