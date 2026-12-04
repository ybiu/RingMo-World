"""
Operational definition of the motion index used for regime routing.

The manuscript (Experiment.tex, Implementation Details) states that samples are
filtered with a **motion index threshold of 0.7**: targets below the threshold
go to the static-target experts, targets above are routed to the dynamic-target
experts. The manuscript does not pin down a closed-form expression, so we define
one here explicitly and deterministically, and keep it in [0, 1] so that the 0.7
threshold is interpretable.

Definition
----------
For a flow field ``F`` and a region mask ``R`` (1 inside the region)::

    MI(F, R) = clip( mean_{p in R} |F(p)| / ref_px , 0, 1 )

``ref_px`` is the displacement (in pixels) that saturates the index at 1.0
(default 10 px, i.e. the 0.7 threshold corresponds to ~7 px of mean motion in
the region). This makes the index scale-aware rather than scale-invariant, which
is the intended behaviour for the "seconds vs. years" regime separation.

The regime uses two regional indices:

* ``mi_target`` -- motion inside the target mask (object dynamics)
* ``mi_bg``     -- motion outside the target mask (background dynamics)

Relationship to the word "static"
---------------------------------
"Static" in SOSB/DOSB/DODB denotes the **absence of relative displacement
between the camera and the scene**, which is exactly what this index measures
(it is built from optical-flow magnitude). It does **not** mean "nothing changes
visually". Appearance change -- seasonal variation, land-cover conversion, urban
expansion -- alters the content of a layer without displacing it, and therefore
leaves the motion index near zero. A fixed-viewpoint satellite nadir time series
is consequently an SOSB scene even when the city beneath it grows substantially;
that appearance change is produced by the generative pathway, not by warping.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .flow import flow_magnitude

__all__ = ["compute_region_motion_index", "compute_regime_indices"]

DEFAULT_REF_PX = 10.0


def compute_region_motion_index(
    flow: np.ndarray,
    region_mask: Optional[np.ndarray] = None,
    ref_px: float = DEFAULT_REF_PX,
    clip: bool = True,
) -> float:
    """
    Motion index of Eq.-style dynamics inside ``region_mask``.

    Returns a scalar in [0, 1] (when ``clip=True``). ``region_mask=None`` means
    the whole frame.
    """
    if ref_px <= 0:
        raise ValueError("ref_px must be positive")
    mag = flow_magnitude(flow)

    if region_mask is None:
        mean_mag = float(mag.mean())
    else:
        w = np.asarray(region_mask, dtype=np.float64)
        if w.shape != mag.shape:
            raise ValueError(f"mask shape {w.shape} != flow shape {mag.shape}")
        denom = float(w.sum())
        if denom < 1e-8:
            return 0.0
        mean_mag = float((mag * w).sum() / denom)

    value = mean_mag / float(ref_px)
    return float(np.clip(value, 0.0, 1.0)) if clip else float(value)


def compute_regime_indices(
    flow: np.ndarray,
    target_mask: Optional[np.ndarray] = None,
    ref_px: float = DEFAULT_REF_PX,
) -> Tuple[float, float]:
    """
    Return ``(mi_target, mi_bg)`` for one (flow, mask) pair.

    ``mi_target`` averages |F| inside the target mask, ``mi_bg`` averages |F|
    outside it.
    """
    flow = np.asarray(flow, dtype=np.float64)
    if target_mask is None:
        full = np.ones(flow.shape[:2], dtype=np.float64)
        target_mask = full
    target_mask = np.asarray(target_mask, dtype=np.float64)
    mi_target = compute_region_motion_index(flow, target_mask, ref_px=ref_px)
    mi_bg = compute_region_motion_index(flow, 1.0 - target_mask, ref_px=ref_px)
    return mi_target, mi_bg
