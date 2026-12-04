"""Self-check for the WR-Model hypergraph and decoupled-attention modules.

Run from the ``external/ijepa`` directory::

    python tests/test_wr_modules.py

Prints a PASS/FAIL line per check and exits non-zero on any failure.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.vision_transformer import vit_tiny
from src.models.hypergraph import HypergraphCorrelation, knn_hyperedges
from src.models.decoupled_attention import DecoupledBlock

CHECKS = []


def check(name, ok, detail=''):
    CHECKS.append(bool(ok))
    print('  [%s] %s%s' % ('PASS' if ok else 'FAIL', name, ('   ' + detail) if detail else ''))


def brute_force_hypergraph(module, x):
    """Reference propagation with an explicitly built incidence matrix."""
    B, N, D = x.shape
    sim = module.similarity(x)
    k = min(module.k, N)
    H = torch.zeros(B, N, N)
    for b in range(B):
        for e in range(N):
            order = torch.argsort(sim[b, e], descending=True)[:k]
            H[b, order, e] = sim[b, e, order]        # incidence entries carry S_ij
    d_v = H.sum(dim=-1)                       # [B, N]
    d_e = H.sum(dim=1).clamp_min(1e-6)        # [B, N]
    h = module.theta(x)
    e = torch.einsum('bve,bvd->bed', H, h)
    e = e * (module.edge_weight / d_e.unsqueeze(-1))
    out = torch.einsum('bve,bed->bvd', H, e)
    out = out / d_v.clamp_min(1e-6).unsqueeze(-1)
    return module.act(out)


def main():
    torch.manual_seed(0)

    print('=== 1. Hypergraph: similarity and KNN hyperedges ===')
    mod = HypergraphCorrelation(dim=16, k=4, residual=False)
    x = torch.randn(2, 9, 16)

    sim = mod.similarity(x).detach()
    d = torch.cdist(x, x) ** 2
    ref = torch.exp(-d / mod.tau.detach())
    check('S_ij = exp(-||v_i - v_j||^2 / tau)', torch.allclose(sim, ref, atol=1e-5),
          'max|diff|=%.2e' % (sim - ref).abs().max())
    check('S_ii == 1', torch.allclose(torch.diagonal(sim, dim1=1, dim2=2), torch.ones(2, 9), atol=1e-5))
    check('S in (0, 1]', bool((sim > 0).all() and (sim <= 1.0 + 1e-5).all()))

    index, weight = knn_hyperedges(sim, 4)
    check('hyperedge shape [B, N, k]', tuple(index.shape) == (2, 9, 4), 'shape=%s' % (tuple(index.shape),))
    eye = torch.eye(9).unsqueeze(0).expand(2, 9, 9)
    self_in = eye.gather(-1, index).sum(-1)
    check('every hyperedge contains its own node', bool((self_in == 1).all()))

    # -- KNN against brute force
    ok_knn = True
    for b in range(2):
        for e in range(9):
            order = torch.argsort(sim[b, e], descending=True)[:4]
            if set(order.tolist()) != set(index[b, e].tolist()):
                ok_knn = False
    check('KNN matches brute-force top-k', ok_knn)
    check('hyperedge weights are the true S_ij',
          torch.allclose(weight, sim.gather(-1, index), atol=1e-5))

    print('=== 2. Hypergraph: HGNN+ propagation ===')
    with torch.no_grad():
        mod.theta.weight.normal_(0, 0.5)
        out = mod(x)
        ref_out = brute_force_hypergraph(mod, x)
    check('propagation matches explicit H / D_v / D_e',
          torch.allclose(out, ref_out, atol=1e-4), 'max|diff|=%.2e' % (out - ref_out).abs().max())
    check('output shape preserved', tuple(out.shape) == (2, 9, 16))

    zero_mod = HypergraphCorrelation(dim=16, k=4, residual=False)
    check('zero-init Theta gives an exact no-op',
          torch.allclose(zero_mod(x), torch.zeros_like(x), atol=1e-6))

    res_mod = HypergraphCorrelation(dim=16, k=4, residual=True)
    check('residual form is the identity at init',
          torch.allclose(res_mod(x), x, atol=1e-6))

    learn_mod = HypergraphCorrelation(dim=16, k=4, learnable_temperature=True)
    check('tau is learnable', bool(learn_mod.raw_tau.requires_grad))
    # -- Theta must be non-zero for tau to influence the output: with the
    #    zero-init Theta the propagated features are identically zero.
    with torch.no_grad():
        learn_mod.theta.weight.normal_(0, 0.5)
    learn_mod(x).sum().backward()
    check('tau receives gradient', learn_mod.raw_tau.grad is not None
          and float(learn_mod.raw_tau.grad.abs()) > 0,
          'grad=%.3e' % float(learn_mod.raw_tau.grad))
    check('tau is positive', float(learn_mod.tau.detach()) > 0, 'tau=%.4f' % float(learn_mod.tau.detach()))

    frozen = HypergraphCorrelation(dim=16, k=4, learnable_temperature=False)
    check('tau can be frozen', not bool(frozen.raw_tau.requires_grad))

    big = HypergraphCorrelation(dim=8, k=3, chunk_size=4, residual=False)
    with torch.no_grad():
        big.theta.weight.normal_(0, 0.5)
        xb = torch.randn(1, 11, 8)
        chunked = big(xb)
        big.chunk_size = 11
        whole = big(xb)
    check('chunked and unchunked propagation agree',
          torch.allclose(chunked, whole, atol=1e-5), 'max|diff|=%.2e' % (chunked - whole).abs().max())

    print('=== 3. Decoupled attention ===')
    blk = DecoupledBlock(dim=32, num_heads=4, mlp_ratio=2.0)
    T, N = 3, 5
    B = 2
    # -- frames are folded into the batch axis: [B*T, N, D]
    xin = torch.randn(B * T, N, 32)
    y = blk(xin, num_frames=T)
    check('block output shape [B*T, N, D]', tuple(y.shape) == (B * T, N, 32))

    # -- temporal attention must mix frames within a clip, but not across clips
    xa = xin.clone()
    xa[0] = torch.randn(N, 32)              # perturb frame 0 of clip 0 only
    ya = blk(xa, num_frames=T)
    check('changing one frame changes the other frames of the same clip',
          float((ya[1:T] - y[1:T]).abs().max()) > 1e-5)
    check('a clip is not affected by another clip',
          float((ya[T:] - y[T:]).abs().max()) < 1e-6,
          'max|diff|=%.2e' % (ya[T:] - y[T:]).abs().max())

    blk_bypass = DecoupledBlock(dim=32, num_heads=4, mlp_ratio=2.0, bypass_temporal=True)
    blk_bypass.load_state_dict(blk.state_dict())
    yb = blk_bypass(xin, num_frames=T)
    check('stage-1 bypass skips the temporal stage',
          not torch.allclose(yb, y, atol=1e-6))

    # -- with T == 1 the block reduces to spatial attention + MLP
    y1 = blk(xin, num_frames=1)
    check('T == 1 runs as a single-frame block', tuple(y1.shape) == (B * T, N, 32))

    # -- permutation equivariance over the frame axis
    perm = torch.tensor([2, 0, 1])
    xp = xin.reshape(B, T, N, 32)[:, perm].reshape(B * T, N, 32)
    yp = blk(xp, num_frames=T).reshape(B, T, N, 32)
    y0 = y.reshape(B, T, N, 32)
    check('temporal attention is permutation-equivariant over frames',
          torch.allclose(yp, y0[:, perm], atol=1e-5),
          'max|diff|=%.2e' % (yp - y0[:, perm]).abs().max())

    # -- a misaligned num_frames must raise rather than silently skip the stage
    raised = False
    try:
        blk(xin, num_frames=4)
    except ValueError:
        raised = True
    check('misaligned num_frames raises instead of degrading', raised)

    # -- the temporal stage must actually receive gradient
    blk2 = DecoupledBlock(dim=32, num_heads=4, mlp_ratio=2.0)
    blk2(xin, num_frames=T).sum().backward()
    gt = sum(float(p.grad.abs().sum()) for p in blk2.attn_t.parameters() if p.grad is not None)
    gs = sum(float(p.grad.abs().sum()) for p in blk2.attn_s.parameters() if p.grad is not None)
    check('temporal attention receives gradient', gt > 0, 'grad=%.3e' % gt)
    check('spatial attention receives gradient', gs > 0, 'grad=%.3e' % gs)

    print('=== 4. Encoder integration ===')
    enc = vit_tiny(img_size=[64], patch_size=16, decoupled=True, num_frames=4,
                   hypergraph=True, hypergraph_k=4)
    check('encoder uses DecoupledBlock', type(enc.blocks[0]).__name__ == 'DecoupledBlock')
    vid = torch.randn(2, 3, 4, 64, 64)
    out = enc(vid)
    check('video input [B,C,T,H,W] -> [B*T, N, D]', tuple(out.shape) == (8, 16, 192),
          'shape=%s' % (tuple(out.shape),))

    masks = [torch.tensor([[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 11]])]
    out_m = enc(vid, masks)
    check('masked video keeps B*T rows and the kept tokens',
          tuple(out_m.shape) == (8, 6, 192), 'shape=%s' % (tuple(out_m.shape),))

    base = vit_tiny(img_size=[64], patch_size=16)
    check('plain encoder unchanged (backward compatible)',
          tuple(base(torch.randn(2, 3, 64, 64)).shape) == (2, 16, 192))
    check('plain encoder has no hypergraph module', base.hypergraph_module is None)

    enc.set_stage(1)
    check('stage 1 bypasses temporal attention', enc.blocks[0].bypass_temporal)
    tr1 = sum(p.numel() for p in enc.parameters() if p.requires_grad)
    enc.set_stage(2)
    check('stage 2 restores temporal attention', not enc.blocks[0].bypass_temporal)
    tr2 = sum(p.numel() for p in enc.parameters() if p.requires_grad)
    check('stage 2 freezes spatial attention and MLP', tr2 < tr1,
          'trainable %d -> %d' % (tr1, tr2))
    sp = all(not p.requires_grad for p in enc.blocks[0].attn_s.parameters())
    tp = all(p.requires_grad for p in enc.blocks[0].attn_t.parameters())
    check('stage 2: spatial frozen, temporal trainable', sp and tp)
    check('stage 2 keeps the hypergraph trainable',
          any(p.requires_grad for p in enc.hypergraph_module.parameters()))

    # -- end to end: a stage-2 backward pass must reach the temporal attention
    enc.zero_grad()
    enc(vid, masks).sum().backward()
    grads = {n: p.grad for n, p in enc.named_parameters() if p.grad is not None}
    gt = sum(float(g.abs().sum()) for n, g in grads.items() if 'attn_t' in n)
    gs = sum(float(g.abs().sum()) for n, g in grads.items() if 'attn_s' in n)
    check('end-to-end backward reaches the temporal attention', gt > 0, 'grad=%.3e' % gt)
    check('end-to-end backward does not reach the frozen spatial attention',
          gs == 0.0, 'grad=%.3e' % gs)
    check('end-to-end backward reaches the hypergraph',
          any(float(g.abs().sum()) > 0 for n, g in grads.items() if 'hypergraph' in n))

    # -- the training configurations run under bfloat16 autocast
    with torch.autocast('cpu', dtype=torch.bfloat16):
        out_bf = enc(vid)
    check('bfloat16 autocast forward runs and stays finite',
          tuple(out_bf.shape) == (8, 16, 192) and bool(torch.isfinite(out_bf).all()),
          'dtype=%s' % out_bf.dtype)

    # -- a clip whose frame count contradicts an explicit num_frames is rejected
    raised = False
    try:
        enc(torch.randn(2, 3, 3, 64, 64), num_frames=4)
    except ValueError:
        raised = True
    check('explicit num_frames contradicting the input raises', raised)
    out_auto = enc(torch.randn(2, 3, 3, 64, 64), num_frames=None)
    check('num_frames=None takes T from the input', tuple(out_auto.shape) == (6, 16, 192),
          'shape=%s' % (tuple(out_auto.shape),))

    print('=== 5. Cost of decoupling ===')
    Tn, Nn, D = 8, 196, 192
    joint = Tn * Nn
    full = joint * joint
    dec = Tn * (Nn * Nn) + Nn * (Tn * Tn)
    check('decoupled attention is cheaper than joint attention', dec < full,
          'joint=%d decoupled=%d ratio=%.3f' % (full, dec, dec / float(full)))

    print('\n' + '=' * 62)
    passed = sum(CHECKS)
    print('SUMMARY: %d/%d checks passed, %d failed' % (passed, len(CHECKS), len(CHECKS) - passed))
    print('=' * 62)
    return 0 if passed == len(CHECKS) else 1


if __name__ == '__main__':
    sys.exit(main())
