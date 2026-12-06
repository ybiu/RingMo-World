"""Self-check for the progressive multi-modal masking.

Run from the ``external/ijepa`` directory::

    python tests/test_multimodal_masking.py

Prints a PASS/FAIL line per check and exits non-zero on any failure.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.masks.multimodal import ProgressiveMultiModalMaskCollator, mask_ratio, MODES

CHECKS = []


def check(name, ok, detail=''):
    CHECKS.append(bool(ok))
    print('  [%s] %s%s' % ('PASS' if ok else 'FAIL', name, ('   ' + detail) if detail else ''))


def clip_batch(B, T, C=3, H=64, W=64):
    return [torch.randn(C, T, H, W) for _ in range(B)]


def main():
    print('=== 1. Progressive ratio m(t) ===')
    r0 = mask_ratio(0, 1000, 0.15, 0.85, p=1.0)
    r_mid = mask_ratio(500, 1000, 0.15, 0.85, p=1.0)
    r_end = mask_ratio(1000, 1000, 0.15, 0.85, p=1.0)
    check('m(0) == m_min', abs(r0 - 0.15) < 1e-9, 'm(0)=%.4f' % r0)
    check('m(T_max) == m_max', abs(r_end - 0.85) < 1e-9, 'm(T_max)=%.4f' % r_end)
    check('m(t) is monotonically increasing', r0 < r_mid < r_end,
          '%.4f < %.4f < %.4f' % (r0, r_mid, r_end))
    check('m(T_max/2) == midpoint for p=1', abs(r_mid - 0.5) < 1e-9, 'm=%.4f' % r_mid)

    # -- p controls the progression rate
    rp2 = mask_ratio(500, 1000, 0.15, 0.85, p=2.0)
    check('p > 1 slows the early progression', rp2 < r_mid, 'p=2 -> %.4f vs p=1 -> %.4f' % (rp2, r_mid))
    rp_half = mask_ratio(500, 1000, 0.15, 0.85, p=0.5)
    check('p < 1 accelerates the early progression', rp_half > r_mid,
          'p=0.5 -> %.4f' % rp_half)

    # -- clamping
    check('t beyond T_max clamps to m_max', abs(mask_ratio(5000, 1000, 0.15, 0.85) - 0.85) < 1e-9)
    check('total_steps <= 0 falls back to m_max', abs(mask_ratio(0, 0, 0.15, 0.85) - 0.85) < 1e-9)

    print('=== 2. Mode sampling ===')
    col = ProgressiveMultiModalMaskCollator(input_size=64, patch_size=16, num_frames=8,
                                            total_steps=100, modes=MODES)
    seen = set()
    for _ in range(300):
        g = torch.Generator()
        g.manual_seed(_)
        seen.add(col.sample_mode(g))
    check('all three modes are sampled', seen == set(MODES), 'seen=%s' % sorted(seen))

    # -- roughly uniform
    counts = {m: 0 for m in MODES}
    for s in range(900):
        g = torch.Generator()
        g.manual_seed(s)
        counts[col.sample_mode(g)] += 1
    check('modes are sampled roughly uniformly',
          all(200 <= v <= 400 for v in counts.values()), str(counts))

    print('=== 3. Frame subsets per mode ===')
    T = 8
    g = torch.Generator()
    g.manual_seed(0)
    kept, held = col._frame_subset('tube', 0.5, g)
    check('tube keeps every frame and holds out none', kept == list(range(T)) and held == [],
          'kept=%s held=%s' % (kept, held))

    kept, held = col._frame_subset('causal', 0.5, g)
    check('causal keeps the past and holds out the future',
          kept == list(range(4)) and held == list(range(4, T)),
          'kept=%s held=%s' % (kept, held))
    check('causal context and target do not overlap', not (set(kept) & set(held)))
    check('causal keeps the first frame', kept[0] == 0)

    kept, held = col._frame_subset('intermediate', 0.25, g)
    check('intermediate holds out interior frames only',
          all(0 < f < T - 1 for f in held) and 0 in kept and (T - 1) in kept,
          'kept=%s held=%s' % (kept, held))
    check('intermediate context and target do not overlap', not (set(kept) & set(held)))

    kept, held = col._frame_subset('intermediate', 1.0, g)
    check('intermediate at ratio 1.0 keeps only the endpoints',
          kept == [0, T - 1], 'kept=%s held=%s' % (kept, held))

    print('=== 4. Collated output ===')
    col2 = ProgressiveMultiModalMaskCollator(input_size=64, patch_size=16, num_frames=8,
                                             total_steps=1000, modes=('tube',), m_min=0.5, m_max=0.5)
    batch = clip_batch(3, 8)
    out = col2(batch)
    collated, masks_enc, masks_pred, f_enc, f_pred = out
    check('collator returns 5 items', len(out) == 5)
    check('clips are collated to [B, C, T, H, W]', tuple(collated[0].shape) == (3, 3, 8, 64, 64),
          'shape=%s' % (tuple(collated[0].shape),))
    check('masks_enc is a list of [B, n_keep]', len(masks_enc) == 1 and masks_enc[0].dim() == 2)
    check('masks_pred is a list of [B, n_keep]', len(masks_pred) == 1 and masks_pred[0].dim() == 2)
    check('frame indices are tensors', f_enc.dtype == torch.long and f_pred.dtype == torch.long)

    # -- tube: context and target partition the grid for EVERY sample
    n_patches = (64 // 16) ** 2
    ctx_all, pred_all = masks_enc[0], masks_pred[0]
    partitions = []
    for b in range(ctx_all.shape[0]):
        a = set(ctx_all[b].tolist())
        p = set(pred_all[b].tolist())
        partitions.append((a | p) == set(range(n_patches)) and not (a & p))
    check('tube context/target partition the grid for every sample', all(partitions),
          'samples=%d bad=%d' % (len(partitions), partitions.count(False)))

    # -- the target block must be rectangular for every sample
    def is_rectangle(idx):
        grid = torch.zeros(n_patches, dtype=torch.int32)
        grid[idx] = 1
        grid = grid.reshape(64 // 16, 64 // 16)
        rows = torch.nonzero(grid.any(dim=1)).squeeze(-1)
        cols = torch.nonzero(grid.any(dim=0)).squeeze(-1)
        if len(rows) == 0 or len(cols) == 0:
            return False
        return bool(grid[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1].all())

    rects = [is_rectangle(p) for p in pred_all]
    check('tube target is a contiguous spatial block for every sample', all(rects),
          'samples=%d bad=%d' % (len(rects), rects.count(False)))

    # -- frame-level modes report their subsets
    col3 = ProgressiveMultiModalMaskCollator(input_size=64, patch_size=16, num_frames=8,
                                             total_steps=1000, modes=('causal',), m_min=0.5, m_max=0.5)
    _, m_enc, m_pred, f_enc, f_pred = col3(clip_batch(2, 8))
    check('causal context mask keeps every patch', len(m_enc[0][0]) == n_patches,
          'n=%d' % len(m_enc[0][0]))
    check('causal reports split frame subsets', len(f_enc) == 4 and len(f_pred) == 4,
          'enc=%s pred=%s' % (f_enc.tolist(), f_pred.tolist()))

    # -- the ratio follows the step counter
    col4 = ProgressiveMultiModalMaskCollator(input_size=64, patch_size=16, num_frames=8,
                                             total_steps=10, modes=('tube',), m_min=0.2, m_max=0.8)
    ratios = []
    for _ in range(12):
        col4(clip_batch(1, 8))
        ratios.append(mask_ratio(col4._itr_counter.value, 10, 0.2, 0.8))
    check('ratio advances with the step counter', ratios[0] < ratios[-1],
          '%.3f -> %.3f' % (ratios[0], ratios[-1]))

    print('=== 5. Single-frame clips ===')
    col5 = ProgressiveMultiModalMaskCollator(input_size=64, patch_size=16, num_frames=1,
                                             total_steps=100, modes=MODES)
    _, m_enc, m_pred, f_enc, f_pred = col5([torch.randn(3, 64, 64) for _ in range(2)])
    check('single-frame clips fall back to the spatial mode',
          len(f_enc) == 1 and len(f_pred) == 0, 'enc=%s pred=%s' % (f_enc.tolist(), f_pred.tolist()))
    check('single-frame masks stay within the patch grid',
          int(m_enc[0].max()) < n_patches and int(m_pred[0].max()) < n_patches)

    print('=== 6. Encoder / predictor integration ===')
    from src.models.vision_transformer import vit_tiny
    enc = vit_tiny(img_size=[64], patch_size=16, decoupled=True, num_frames=4,
                   hypergraph=True, hypergraph_k=4)
    pred_net = __import__('src.models.vision_transformer', fromlist=['vit_predictor']).vit_predictor(
        num_patches=n_patches, embed_dim=enc.embed_dim, predictor_embed_dim=96, depth=2,
        num_heads=enc.num_heads)

    col6 = ProgressiveMultiModalMaskCollator(input_size=64, patch_size=16, num_frames=4,
                                             total_steps=100, modes=MODES, m_min=0.5, m_max=0.5)
    for mode in MODES:
        col6.modes = (mode,)
        _, m_enc, m_pred, f_enc, f_pred = col6(clip_batch(2, 4))
        imgs = torch.randn(2, 3, 4, 64, 64)
        ctx = imgs.index_select(2, f_enc)
        n_ctx, n_tgt = int(f_enc.numel()), int(f_pred.numel())
        tgt = imgs.index_select(2, f_pred) if n_tgt > 0 else None
        try:
            z = enc(ctx, [m_enc[0]], num_frames=n_ctx)
            z = pred_net(z, [m_enc[0]], [m_pred[0]], num_frames=n_ctx, target_frames=n_tgt)
            ok = z.shape[1] == len(m_pred[0][0])
            check('%s mode runs through encoder and predictor' % mode, ok,
                  'ctx_frames=%d tgt_frames=%d out=%s' % (n_ctx, n_tgt, tuple(z.shape)))
        except Exception as e:
            check('%s mode runs through encoder and predictor' % mode, False,
                  '%s: %s' % (type(e).__name__, str(e)[:90]))

    print('\n' + '=' * 62)
    passed = sum(CHECKS)
    print('SUMMARY: %d/%d checks passed, %d failed' % (passed, len(CHECKS), len(CHECKS) - passed))
    print('=' * 62)
    return 0 if passed == len(CHECKS) else 1


if __name__ == '__main__':
    sys.exit(main())
