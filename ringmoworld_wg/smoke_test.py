"""
Self-contained smoke test for the WG-Model decoupled-generation implementation.

NumPy-only parts (flow / warp / decomposition / routing) always run; the LoRA
experts and CogVideoX hooks are additionally exercised when PyTorch is present.
Prints a PASS/FAIL summary and exits non-zero on any failure.

Usage
-----
    python3 smoke_test.py            # from anywhere
    python3 -m ringmoworld_wg.smoke_test
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from ringmoworld_wg.decompose import (
    TargetMotionState,
    compose_frame,
    decompose_frame,
    sinusoidal_position_encoding,
)
from ringmoworld_wg.flow import estimate_flow, flow_magnitude, warp
from ringmoworld_wg.motion_index import compute_regime_indices
from ringmoworld_wg.router import Regime, RegimeRouter, group_by_regime

H = W = 96
REF_PX = 10.0                        # motion index saturation
SHIFT = 12                           # px displacement per axis in the synthetic scenes
EXPECT_MAG = SHIFT * np.sqrt(2.0)    # crops are shifted diagonally -> |F| = 12*sqrt(2)
TGT = 10                             # target patch size (SHIFT > TGT so the target never overlaps itself)
SEARCH = 24                          # block-matching search radius
TGT_SCALE = 4                        # finer texture for the small target patch
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok), detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"   {detail}" if detail else ""))


def _upsample_bilinear(a: np.ndarray, scale: int) -> np.ndarray:
    h, w = a.shape
    Hh, Ww = h * scale, w * scale
    yi = np.arange(Hh) / scale
    xi = np.arange(Ww) / scale
    y0 = np.floor(yi).astype(np.int64); x0 = np.floor(xi).astype(np.int64)
    y1 = np.minimum(y0 + 1, h - 1); x1 = np.minimum(x0 + 1, w - 1)
    wy = (yi - y0)[:, None]; wx = (xi - x0)[None, :]
    return (a[np.ix_(y0, x0)] * (1 - wy) * (1 - wx) + a[np.ix_(y1, x0)] * wy * (1 - wx)
            + a[np.ix_(y0, x1)] * (1 - wy) * wx + a[np.ix_(y1, x1)] * wy * wx)


def texture(rng: np.random.Generator, h: int, w: int, scale: int = 12) -> np.ndarray:
    """
    Band-limited random field with a correlation length of ~``scale`` pixels.

    Built by bilinearly upsampling a low-resolution white-noise field, so it has
    gradients everywhere, no flat regions and no periodicity. Its feature size is
    comparable to the displacement under test, which is what makes both the
    block-matching and the Farneback backend well-posed on it.
    """
    low = rng.random((h // scale + 3, w // scale + 3))
    field = _upsample_bilinear(low, scale)[:h, :w]
    return np.clip((field - field.min()) / (field.max() - field.min() + 1e-12), 0.0, 1.0)


def section(title: str) -> None:
    print(f"\n=== {title} ===")


# --------------------------------------------------------------------------- #
# synthetic scenes: one per regime
# --------------------------------------------------------------------------- #
def scene_sosb(rng):
    """Static object on a static background -> SOSB."""
    V0 = texture(rng, H, W)
    V1 = V0.copy()
    M = np.zeros((H, W)); M[30:60, 30:60] = 1.0
    return V0, V1, M


def scene_dosb(rng):
    """Object displaced SHIFT px on a static background -> DOSB."""
    big = texture(rng, H + SHIFT + 20, W + SHIFT + 20)
    bg = big[:H, :W]
    V0, V1 = bg.copy(), bg.copy()
    tgt = texture(rng, TGT, TGT, scale=TGT_SCALE)
    V0[30:30 + TGT, 30:30 + TGT] = tgt
    V1[30 + SHIFT:30 + SHIFT + TGT, 30 + SHIFT:30 + SHIFT + TGT] = tgt
    M = np.zeros((H, W)); M[30 + SHIFT:30 + SHIFT + TGT, 30 + SHIFT:30 + SHIFT + TGT] = 1.0
    return V0, V1, M


def scene_dodb(rng):
    """Object and background both displaced SHIFT px -> DODB."""
    big = texture(rng, H + SHIFT + 20, W + SHIFT + 20)
    V0 = big[:H, :W].copy()
    V1 = big[SHIFT:SHIFT + H, SHIFT:SHIFT + W].copy()
    tgt = texture(rng, TGT, TGT, scale=TGT_SCALE)
    V0[30:30 + TGT, 30:30 + TGT] = tgt
    V1[30 + SHIFT:30 + SHIFT + TGT, 30 + SHIFT:30 + SHIFT + TGT] = tgt
    M = np.zeros((H, W)); M[30 + SHIFT:30 + SHIFT + TGT, 30 + SHIFT:30 + SHIFT + TGT] = 1.0
    return V0, V1, M


def _flow_kwargs(backend: str) -> dict:
    return {"search": SEARCH} if backend == "block" else {}# --------------------------------------------------------------------------- #
def main() -> int:
    rng = np.random.default_rng(0)

    section("1. Optical flow + warping operator W (Eq.4)")
    big = texture(rng, H + SHIFT + 20, W + SHIFT + 20)
    a, b = big[:H, :W], big[SHIFT:SHIFT + H, SHIFT:SHIFT + W]
    for backend in ("block", "auto"):
        try:
            f = estimate_flow(a, b, backend=backend, **_flow_kwargs(backend))
        except Exception as exc:
            check(f"estimate_flow[{backend}] runs", False, repr(exc))
            continue
        finite = bool(np.isfinite(f).all()) and tuple(f.shape) == (H, W, 2)
        mag = flow_magnitude(f)
        warped = warp(a, f)
        # ignore a border band that legitimately falls off-frame during warping
        crop = slice(0, H - SHIFT - 4), slice(0, W - SHIFT - 4)
        err = float(np.abs(warped[crop] - b[crop]).mean())
        med = float(np.median(mag[H // 4: 3 * H // 4, W // 4: 3 * W // 4]))

        check(
            f"estimate_flow[{backend}] returns a finite (H, W, 2) field",
            finite,
            f"mean|F|={mag.mean():.3f} median|F|={med:.3f}",
        )
        if backend == "block":
            # our own estimator + our own warping operator: asserted exactly
            check(
                f"median|F| ~= {EXPECT_MAG:.1f} px (reference estimator)",
                abs(med - EXPECT_MAG) <= 3.0,
                f"median={med:.3f}",
            )
            check(
                "warp reconstructs the translated background (Eq.4, reference estimator)",
                err < 0.06,
                f"MAE={err:.4f}",
            )
        else:
            # OpenCV Farneback is third-party; its accuracy is content-dependent,
            # so we report it instead of asserting it. Routing correctness is
            # carried by the oracle checks and by the block backend below.
            print(f"       note: farneback is content-dependent -> MAE={err:.4f} (reported, not asserted)")

    section("2. Frame decomposition (Eq.3) and motion state (Eq.6)")
    V = texture(rng, H, W)
    M = np.zeros((H, W)); M[20:40, 20:40] = 1.0
    B, O = decompose_frame(V, M)
    rec = compose_frame(B, O, M)
    check("Eq.3 round trip: compose(decompose(V)) == V", np.allclose(rec, V, atol=1e-12))
    check("background layer is zero inside the target region", float(np.abs(B * M).max()) < 1e-12)
    check("target layer is zero outside the target region", float(np.abs(O * (1 - M)).max()) < 1e-12)

    S = TargetMotionState.zeros(dim=2)
    S.velocity[:] = 1.0
    S2 = S.step()
    check(
        "Eq.6 constant-velocity transition",
        np.allclose(S2.position, [1.0, 1.0]) and np.allclose(S2.velocity, [1.0, 1.0]),
    )
    pe = sinusoidal_position_encoding(np.array([[1.0, 2.0]]), num_frequencies=4, dim=2)
    check("position encoding P_t shape", pe.shape == (1, 2 * 2 * 4), f"shape={tuple(pe.shape)}")

    section("3. Regime routing by motion index (threshold 0.7)")
    router = RegimeRouter(threshold=0.7, ref_px=REF_PX)

    # 3a. routing *rule* correctness, on oracle flow fields (independent of the
    #     flow estimator): uniform magnitude inside/outside the target mask.
    def oracle_flow(mag_in: float, mag_out: float) -> np.ndarray:
        f = np.zeros((H, W, 2))
        f[..., 0] = mag_out
        f[30:60, 30:60, 0] = mag_in
        return f

    mask_o = np.zeros((H, W)); mask_o[30:60, 30:60] = 1.0
    oracle_cases = [
        ("oracle static/static -> SOSB", 0.0, 0.0, Regime.SOSB),
        ("oracle dynamic/static -> DOSB", 20.0, 0.0, Regime.DOSB),
        ("oracle dynamic/dynamic -> DODB", 20.0, 20.0, Regime.DODB),
        ("oracle just above threshold (0.71) -> dynamic", 7.1, 0.0, Regime.DOSB),
        ("oracle just below threshold (0.69) -> static", 6.9, 0.0, Regime.SOSB),
    ]
    for label, mi_in, mi_out, expected in oracle_cases:
        flow = oracle_flow(mi_in, mi_out)
        t_idx, b_idx = compute_regime_indices(flow, mask_o, ref_px=REF_PX)
        got = router.route(t_idx, b_idx)
        check(label, got is expected, f"mi_target={t_idx:.3f} mi_bg={b_idx:.3f} -> {got.value}")

    # 3b/3c. end-to-end routing on synthetic scenes, per flow backend.
    expectations = [
        ("SOSB scene (static object / static bg)", scene_sosb, Regime.SOSB),
        ("DOSB scene (moving object / static bg)", scene_dosb, Regime.DOSB),
        ("DODB scene (moving object / moving bg)", scene_dodb, Regime.DODB),
    ]
    for label, builder, expected in expectations:
        V0, V1, M = builder(rng)
        for backend in ("block", "auto"):
            try:
                regime, mi_t, mi_b, _ = router.route_frames(
                    V0, V1, M, flow_backend=backend, **_flow_kwargs(backend)
                )
            except Exception as exc:
                check(f"{label} [{backend}]", False, repr(exc))
                continue
            detail = f"mi_target={mi_t:.3f}  mi_bg={mi_b:.3f}"
            if backend == "block":
                check(f"{label} [{backend}] -> {regime.value}", regime is expected, f"{detail}  (expected {expected.value})")
            else:
                check(
                    f"{label} [{backend}] -> {regime.value} (reported, not asserted)",
                    isinstance(regime, Regime),
                    detail,
                )

    groups = group_by_regime([Regime.SOSB, Regime.DODB, Regime.SOSB])
    check("group_by_regime buckets batch indices", groups == {Regime.SOSB: [0, 2], Regime.DODB: [1]}, str(groups))

    section("4. LoRA experts (rank 128) and grouped dispatch")
    try:
        import torch
        import torch.nn as nn
    except Exception as exc:
        check("torch import", False, repr(exc))
        return _summary()

    from ringmoworld_wg.cogvideox_patch import (
        RouteConfig,
        WRFeatureConditioner,
        fuse_prompt_and_features,
        install_expert_routing,
    )
    from ringmoworld_wg.experts import (
        ExpertRouterExecutor,
        MultiExpertLoRA,
        count_trainable,
        inject_lora_experts,
    )

    torch.manual_seed(0)
    base = nn.Linear(256, 256)
    x = torch.randn(4, 256)
    base_out = base(x).detach()

    me = MultiExpertLoRA(base, r=128)
    me.set_active(Regime.SOSB)
    check("LoRA is the identity at init (B=0)", torch.allclose(me(x), base_out, atol=1e-6))
    check("base layer is frozen", all(not p.requires_grad for p in me.experts[Regime.SOSB.value].base.parameters()))

    opt = torch.optim.SGD([p for p in me.parameters() if p.requires_grad], lr=0.1)
    ((me(x) ** 2).mean()).backward()
    opt.step()
    y_sosb = me(x).detach()
    check("LoRA changes the output after one step", not torch.allclose(y_sosb, base_out, atol=1e-6))

    me.set_active(Regime.DODB)
    y_dodb = me(x).detach()
    check(
        "experts are independent (untouched expert still identity)",
        torch.allclose(y_dodb, base_out, atol=1e-6) and not torch.allclose(y_dodb, y_sosb),
    )

    stats = count_trainable(me)
    per_expert = 2 * 128 * 256
    check(
        "rank-128 LoRA parameter count",
        stats["lora"] == 3 * per_expert,
        f"lora={stats['lora']} (expected 3 x {per_expert} = {3 * per_expert})",
    )

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.to_q = nn.Linear(64, 64)

        def forward(self, t):
            return self.to_q(t)

    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([Block() for _ in range(2)])

        def forward(self, t):
            for blk in self.blocks:
                t = blk(t)
            return t

    toy = Toy()
    injected = inject_lora_experts(toy, target_suffixes=("to_q", "to_k", "to_v", "to_out"), r=128)
    check("inject_lora_experts finds attention projections", len(injected) == 2, f"injected={len(injected)}")
    check("wrapped model forward still runs", tuple(toy(torch.randn(3, 64)).shape) == (3, 64))

    toy2 = Toy()
    installed = install_expert_routing(toy2, RouteConfig(lora_rank=128))
    s = count_trainable(toy2)
    check(
        "install_expert_routing freezes backbone, keeps LoRA trainable",
        bool(installed) and s["trainable"] == s["lora"] and s["lora"] > 0,
        f"trainable={s['trainable']} lora={s['lora']} total={s['total']}",
    )

    regimes = [Regime.SOSB, Regime.DODB, Regime.SOSB, Regime.DOSB]
    X = torch.randn(4, 256)
    executor = ExpertRouterExecutor([me])
    out = executor.run_batched(regimes, lambda idx: me(X[idx]))
    ref = torch.empty_like(out)
    for i, r in enumerate(regimes):
        me.set_active(r)
        ref[i] = me(X[i:i + 1])[0]
    check(
        "run_batched preserves sample order",
        tuple(out.shape) == (4, 256) and torch.allclose(out, ref, atol=1e-6),
    )

    section("5. CogVideoX WR feature conditioning")
    cond = WRFeatureConditioner(wr_feature_dim=32, hidden_size=64)
    pe_t = torch.randn(2, 10, 64)
    zwr = torch.randn(2, 5, 32)
    fused = fuse_prompt_and_features(pe_t, cond, zwr)
    check("conditioning tokens are concatenated", tuple(fused.shape) == (2, 15, 64), f"shape={tuple(fused.shape)}")
    check("conditioning is a no-op at init (scale=0)", torch.allclose(fused[:, 10:], torch.zeros(2, 5, 64)))
    check("unconditioned path is unchanged", torch.allclose(fuse_prompt_and_features(pe_t, None, None), pe_t))

    return _summary()


def _summary() -> int:
    print("\n" + "=" * 62)
    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print(f"SUMMARY: {len(RESULTS) - n_fail}/{len(RESULTS)} checks passed, {n_fail} failed")
    for name, ok, detail in RESULTS:
        if not ok:
            print(f"  FAILED: {name}   {detail}")
    print("=" * 62)
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
