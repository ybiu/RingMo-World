"""
Regime router: assign each sample to one of three LoRA experts.

The three regimes of Method.tex, Sec. III-B:

    SOSB  static object  + static background
    DOSB  dynamic object + static background   (F_t ~= 0 for the background)
    DODB  dynamic object + dynamic background

Routing rule (motion index threshold ``tau = 0.7``, Experiment.tex):

    mi_target <  tau                     ->  SOSB
    mi_target >= tau  and  mi_bg <  tau  ->  DOSB
    mi_target >= tau  and  mi_bg >= tau  ->  DODB

The threshold is applied to the *target* motion index first (this is exactly
what the manuscript says: "Targets below the threshold are assigned to the
static-target experts, and targets above are routed to the dynamic-target
experts"); the background index then splits DOSB from DODB.
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .flow import estimate_flow
from .motion_index import DEFAULT_REF_PX, compute_regime_indices

__all__ = ["Regime", "REGIMES", "RegimeRouter", "group_by_regime"]


class Regime(str, Enum):
    """The three regime-specific experts."""

    SOSB = "SOSB"   # static object,   static background
    DOSB = "DOSB"   # dynamic object,  static background
    DODB = "DODB"   # dynamic object,  dynamic background


REGIMES: Tuple[Regime, ...] = (Regime.SOSB, Regime.DOSB, Regime.DODB)

_DESCRIPTION: Dict[Regime, str] = {
    Regime.SOSB: "static object / static background (Eq.4 & Eq.6 reduce to identity)",
    Regime.DOSB: "dynamic object / static background (Eq.6 drives the target, F_t ~= 0)",
    Regime.DODB: "dynamic object / dynamic background (long-horizon environmental change)",
}


class RegimeRouter:
    """Motion-index based router with a configurable threshold (default 0.7)."""

    def __init__(self, threshold: float = 0.7, ref_px: float = DEFAULT_REF_PX):
        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        self.threshold = float(threshold)
        self.ref_px = float(ref_px)

    # -- core decision ------------------------------------------------------ #
    def route(self, mi_target: float, mi_bg: float) -> Regime:
        """Apply the routing rule to a pair of motion indices."""
        if mi_target < self.threshold:
            return Regime.SOSB
        return Regime.DOSB if mi_bg < self.threshold else Regime.DODB

    def route_indices(self, indices: Sequence[Tuple[float, float]]) -> List[Regime]:
        return [self.route(t, b) for (t, b) in indices]

    # -- convenience from raw frames ---------------------------------------- #
    def route_frames(
        self,
        prev_frame: np.ndarray,
        curr_frame: np.ndarray,
        target_mask: Optional[np.ndarray] = None,
        flow_backend: str = "auto",
        **flow_kwargs,
    ) -> Tuple[Regime, float, float, np.ndarray]:
        """
        Estimate the flow, compute the two indices and return
        ``(regime, mi_target, mi_bg, flow)``.

        ``flow_kwargs`` are forwarded to the flow estimator (e.g. ``search`` for
        the block backend, ``winsize`` for Farneback).
        """
        flow = estimate_flow(prev_frame, curr_frame, backend=flow_backend, **flow_kwargs)
        mi_target, mi_bg = compute_regime_indices(flow, target_mask, ref_px=self.ref_px)
        return self.route(mi_target, mi_bg), mi_target, mi_bg, flow

    # -- introspection ------------------------------------------------------ #
    def describe(self, regime: Regime) -> str:
        return _DESCRIPTION[regime]

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"RegimeRouter(threshold={self.threshold}, ref_px={self.ref_px})"


def group_by_regime(regimes: Sequence[Regime]) -> Dict[Regime, List[int]]:
    """
    Group batch indices by regime so a batched forward pass can be executed once
    per expert (the standard way to serve multiple LoRA experts in one batch):

        groups = group_by_regime(router.route_indices(indices))
        for regime, idx in groups.items():
            executor.set_active(regime)
            out[idx] = model(x[idx])
    """
    groups: Dict[Regime, List[int]] = {r: [] for r in REGIMES}
    for i, r in enumerate(regimes):
        groups[r].append(i)
    return {r: idx for r, idx in groups.items() if idx}
