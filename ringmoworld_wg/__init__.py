"""
RingMo-World WG-Model: object-background decoupled generation with
optical-flow-based regime routing.

This package implements, as running code, the formulation described in
RingMo-World_final/sections/Method.tex, Sec. III-B ("WG-Model"):

    Eq.3  V_t = B_t * (1 - M_t) + O_t * M_t                 (frame decomposition)
    Eq.4  B_t = W(B_{t-1}, F_t)                             (flow-based background warping)
    Eq.5  O_t = G(z, P_t, S_t)                              (target generation)
    Eq.6  S_t = f(S_{t-1}) + eps_t                          (motion state transition)

plus the regime router that assigns each sample to one of three
regime-specific LoRA experts (SOSB / DOSB / DODB) using the motion index
with threshold 0.7 (see Experiment.tex, Implementation Details).

Modules
-------
flow            optical-flow estimation (Farneback / block-matching) + warping W
decompose       Eq.3 decomposition, Eq.6 motion-state transition, position encoding
motion_index    operational definition of the motion index in [0, 1]
router          Regime enum + RegimeRouter (threshold 0.7) + dispatch helpers
experts         LoRA (rank 128) layer + multi-expert container + grouped dispatch
cogvideox_patch CogVideoX-Fun integration hooks (feature conditioning + expert routing)
"""

__version__ = "0.1.0"

from .flow import estimate_flow, block_matching_flow, farneback_flow, warp, flow_magnitude
from .decompose import decompose_frame, compose_frame, make_soft_mask, TargetMotionState, sinusoidal_position_encoding
from .motion_index import compute_region_motion_index, compute_regime_indices
from .router import Regime, RegimeRouter, REGIMES, group_by_regime

__all__ = [
    "estimate_flow", "block_matching_flow", "farneback_flow", "warp", "flow_magnitude",
    "decompose_frame", "compose_frame", "make_soft_mask",
    "TargetMotionState", "sinusoidal_position_encoding",
    "compute_region_motion_index", "compute_regime_indices",
    "Regime", "RegimeRouter", "REGIMES", "group_by_regime",
    "__version__",
]
