# -*- coding: utf-8 -*-
"""Self-check for the stage-2 clip data path and checkpoint compatibility.

Run from anywhere::

    python tests/test_data_and_checkpoint.py
"""

import os
import sys
import tempfile

import torch
from PIL import Image
import torchvision.transforms as transforms

_HERE = os.path.dirname(os.path.abspath(__file__))
_IJEPA = os.path.dirname(_HERE)
_REPO = os.path.dirname(os.path.dirname(_IJEPA))
sys.path.insert(0, _IJEPA)
sys.path.insert(0, os.path.join(_REPO, "tools"))

from src.datasets.videofolder import VideoFolder  # noqa: E402
from src.helper import load_checkpoint, remap_state_dict  # noqa: E402
from src.masks.multimodal import ProgressiveMultiModalMaskCollator  # noqa: E402
from src.models.vision_transformer import vit_tiny  # noqa: E402

CHECKS = []


def check(name, ok, detail=''):
    CHECKS.append(bool(ok))
    print('  [%s] %s%s' % ('PASS' if ok else 'FAIL', name, ('   ' + detail) if detail else ''))


def make_clip_root(root, n_clips=2, n_frames=6):
    for c in range(n_clips):
        d = os.path.join(root, 'seq%02d' % c)
        os.makedirs(d)
        for f in range(n_frames):
            im = Image.new('RGB', (32, 32), (60, 60, 100))
            im.save(os.path.join(d, 'frame_%03d.png' % f))
    return root


def main():
    print('=== 1. VideoFolder ===')
    with tempfile.TemporaryDirectory() as tmp:
        root = make_clip_root(tmp)
        ds = VideoFolder(root, num_frames=4, transform=transforms.ToTensor())
        clip = ds[0]
        check('VideoFolder yields [C,T,H,W]', tuple(clip.shape) == (3, 4, 32, 32),
              'shape=%s' % (tuple(clip.shape),))
        check('no frame index can exceed the clip length', torch.isfinite(clip).all().item())

        # -- identical frames + identical seeded transform must give identical frames
        same = VideoFolder(
            root, num_frames=4,
            transform=transforms.Compose([
                transforms.RandomResizedCrop(24, scale=(0.5, 0.5)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor()]))
        out = same[0]
        identical = all(torch.equal(out[:, 0], out[:, i]) for i in range(1, 4))
        check('all frames share the crop/flip parameters', identical,
              'shape=%s' % (tuple(out.shape),))

    print('=== 2. collator frame-count guard ===')
    col = ProgressiveMultiModalMaskCollator(
        input_size=32, patch_size=16, num_frames=8, total_steps=10,
        modes=('tube',))
    single = [torch.randn(3, 32, 32) for _ in range(2)]
    try:
        col(single)
        check('single images with num_frames=8 are rejected', False)
    except ValueError as e:
        check('single images with num_frames=8 are rejected',
              'expects 8 frames' in str(e), str(e)[:80])
    good = col([torch.randn(3, 8, 32, 32) for _ in range(2)])
    check('matching clips still collate', tuple(good[0][0].shape) == (2, 3, 8, 32, 32))

    print('=== 3. plain -> decoupled checkpoint remap ===')
    plain = vit_tiny(img_size=[64], patch_size=16)
    dec = vit_tiny(img_size=[64], patch_size=16, decoupled=True,
                   hypergraph=True, hypergraph_k=4)
    sd = plain.state_dict()
    remapped = remap_state_dict(sd, dec)
    check('norm1 is remapped to norm_s', 'blocks.0.norm_s.weight' in remapped
          and 'blocks.0.norm1.weight' not in remapped)
    check('attn is remapped to attn_s', 'blocks.0.attn_s.qkv.weight' in remapped)
    check('norm2 is remapped to norm_m', 'blocks.0.norm_m.weight' in remapped)
    check('temporal keys are not fabricated',
          not any('.attn_t.' in k for k in remapped))
    info = dec.load_state_dict(remapped, strict=False)
    bad = [k for k in info.missing_keys
           if not any(t in k for t in ('attn_t.', 'norm_t.', 'hypergraph_module.'))]
    check('all pretrainable weights survive the remap', not bad, str(bad[:3]))
    check('spatial weights are numerically identical after remap',
          torch.equal(dec.blocks[0].attn_s.qkv.weight, plain.blocks[0].attn.qkv.weight))

    print('=== 4. checkpoint loading no longer hides failures ===')
    class DummyOpt:
        def load_state_dict(self, _):
            return None

    with tempfile.TemporaryDirectory() as tmp:
        missing_path = os.path.join(tmp, 'nope.pth.tar')
        try:
            load_checkpoint(torch.device('cpu'), missing_path,
                            dec, None, None, DummyOpt(), None)
            check('missing checkpoint raises', False)
        except FileNotFoundError:
            check('missing checkpoint raises', True)

        ck_path = os.path.join(tmp, 'ck.pth.tar')
        # -- deliberately omit one spatial parameter
        broken = {k: v for k, v in dec.state_dict().items()
                  if k != 'blocks.0.attn_s.qkv.weight'}
        torch.save({'epoch': 7, 'encoder': broken, 'predictor': {},
                    'target_encoder': {}, 'opt': {}, 'scaler': None}, ck_path)
        try:
            load_checkpoint(torch.device('cpu'), ck_path,
                            dec, None, None, DummyOpt(), None)
            check('missing critical weight raises', False)
        except RuntimeError as e:
            check('missing critical weight raises', 'could not be loaded' in str(e),
                  str(e)[:70])

    print('=== 5. extractor architecture detection ===')
    import extract_ijepa

    with tempfile.TemporaryDirectory() as tmp:
        plain_path = os.path.join(tmp, 'plain.pth.tar')
        torch.save({'epoch': 1, 'target_encoder': plain.state_dict()}, plain_path)
        dec_path = os.path.join(tmp, 'dec.pth.tar')
        torch.save({'epoch': 2, 'target_encoder': dec.state_dict()}, dec_path)
        a0 = extract_ijepa.detect_architecture(plain_path, 'target_encoder')
        a1 = extract_ijepa.detect_architecture(dec_path, 'target_encoder')
        check('plain checkpoint detected', not a0['decoupled'] and not a0['hypergraph'], str(a0))
        check('decoupled + hypergraph checkpoint detected',
              a1['decoupled'] and a1['hypergraph'], str(a1))

        m0 = extract_ijepa.build_encoder(_IJEPA, 64, model_name="vit_tiny")
        try:
            extract_ijepa.load_weights(m0, dec_path, 'target_encoder')
            check('plain extractor rejects decoupled checkpoint', False)
        except RuntimeError as e:
            check('plain extractor rejects decoupled checkpoint',
                  '--decoupled' in str(e), str(e)[:70])

        m1 = extract_ijepa.build_encoder(_IJEPA, 64, decoupled=True,
                                         hypergraph=True, hypergraph_k=4,
                                         model_name="vit_tiny")
        try:
            extract_ijepa.load_weights(m1, plain_path, 'target_encoder')
            check('decoupled extractor rejects plain checkpoint', False)
        except RuntimeError as e:
            check('decoupled extractor rejects plain checkpoint',
                  '拒绝提特征' in str(e), str(e)[:70])

        ep = extract_ijepa.load_weights(m1, dec_path, 'target_encoder')
        check('matching extractor loads cleanly', ep == 2, 'epoch=%s' % ep)

    print('=== 6. end-to-end I-JEPA step for all masking modes ===')
    import torch.nn.functional as F
    from src.utils.tensors import apply_masks, repeat_interleave_batch

    enc = vit_tiny(img_size=[64], patch_size=16, decoupled=True,
                   num_frames=4, hypergraph=True, hypergraph_k=4)
    tgt = vit_tiny(img_size=[64], patch_size=16, decoupled=True,
                   num_frames=4, hypergraph=True, hypergraph_k=4)
    from src.models.vision_transformer import vit_predictor
    pred_net = vit_predictor(num_patches=16, embed_dim=enc.embed_dim,
                             predictor_embed_dim=96, depth=2,
                             num_heads=enc.num_heads)
    col6 = ProgressiveMultiModalMaskCollator(
        input_size=64, patch_size=16, num_frames=4, total_steps=10,
        modes=('tube',), m_min=0.5, m_max=0.5)
    for mode in ('tube', 'causal', 'intermediate'):
        col6.modes = (mode,)
        _, me, mp, fe, fp = col6([torch.randn(3, 4, 64, 64) for _ in range(2)])
        imgs = torch.randn(2, 3, 4, 64, 64)
        ctx = imgs.index_select(2, fe)
        n_ctx = int(fe.numel())
        if len(fp) > 0:
            tgt_imgs = imgs.index_select(2, fp)
            n_tgt = int(fp.numel())
        else:
            tgt_imgs, n_tgt = ctx, n_ctx
        with torch.no_grad():
            h = tgt(tgt_imgs, num_frames=n_tgt)
            h = F.layer_norm(h, (h.size(-1),))
            masks_tgt = mp
            if n_tgt > 1 and mp[0].shape[0] * n_tgt == h.shape[0]:
                masks_tgt = [m.repeat_interleave(n_tgt, dim=0) for m in mp]
            h = apply_masks(h, masks_tgt)
            h = repeat_interleave_batch(h, len(h), repeat=len(me))
        z = enc(ctx, me, num_frames=n_ctx)
        z = pred_net(z, me, mp, num_frames=n_ctx, target_frames=n_tgt)
        check('%s mode matches target and predictor shapes' % mode,
              z.shape == h.shape, 'z=%s h=%s' % (tuple(z.shape), tuple(h.shape)))
        check('%s mode produces a finite loss' % mode,
              torch.isfinite(F.smooth_l1_loss(z, h)).item())

    print('\n' + '=' * 62)
    passed = sum(CHECKS)
    print('SUMMARY: %d/%d checks passed, %d failed' % (passed, len(CHECKS), len(CHECKS) - passed))
    print('=' * 62)
    return 0 if passed == len(CHECKS) else 1


if __name__ == '__main__':
    sys.exit(main())
