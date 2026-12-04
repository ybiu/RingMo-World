# -*- coding: utf-8 -*-
"""Temporal interpolation inference — RingMo-World / CogVideoX-Fun-V1.1-2b-InP.

Default demo: 5 Chengdu anchors mapped to nominal 2024 months.

Custom scenes: set SEGMENTS_JSON to a JSON file describing your anchor pairs.
See configs/segments_example.json for the expected format, or pass --segments.

Usage:
  # Chengdu built-in demo
  python scripts/inference/run_months.py --jobs feb_may --steps 50 --seed 43

  # Custom anchor pairs
  python scripts/inference/run_months.py --segments my_segments.json --jobs seg1

Environment variables:
  S / WORK_SIZE   square output size (must be a multiple of 16; default: 768)
  VTILE=1         enable VAE tiling (recommended for large sizes)
  SEQOFF=1        sequential CPU offload (saves VRAM, slower)
  STEPS           DDIM steps (default: 50)
"""
import os
import sys
import json
import time
import argparse
import tempfile
import numpy as np
from PIL import Image

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
REPO = os.environ.get('COGVIDEOX_FUN_ROOT', os.getcwd())
os.chdir(REPO)
sys.path.insert(0, REPO)
# ijepa_cond 与本文件同目录；chdir(REPO) 之后仍需保证能 import
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MODEL = os.environ.get('MODEL_DIR', os.path.join(REPO, 'models/Diffusion_Transformer/CogVideoX-Fun-V1.1-2b-InP'))
LORA = os.environ.get('LORA_PATH', os.path.join(MODEL, '_LORA_', 'lora_diffusion_pytorch_model.safetensors'))
DATA = os.environ.get('DATA_DIR', os.path.join(PROJECT_ROOT, 'src'))
OUT = os.environ.get('OUTDIR', os.path.join(PROJECT_ROOT, 'out'))

S = int(os.environ.get('S', os.environ.get('WORK_SIZE', '768')))
assert S % 16 == 0, "S / WORK_SIZE must be a multiple of 16 (got %d)" % S

P_INTERP = ('Interpolate the intermediate frames between the first and the last frame of a satellite '
            'time series. The video is of high quality, highres, ultra-detailed, and the view is very clear.')
NEG = 'The video is not of a high quality, it has a low resolution. Watermark present in each frame. Distortion.'

# Default Chengdu demo segments.
# Override with --segments /path/to/segments.json or SEGMENTS_JSON env var.
# Each entry: {"name": str, "a": "<start_img_stem>", "b": "<end_img_stem>",
#              "n": <num_frames (4k+1)>, "m0": "<label>", "m1": "<label>"}
# "a" and "b" are stems (without extension) of PNG files in DATA_DIR.
_DEFAULT_SEGS = [
    dict(name='feb_may', a='20200229', b='20250525', m0='2024-02', m1='2024-05', n=45),
    dict(name='may_nov', a='20250525', b='20231127', m0='2024-05', m1='2024-11', n=45),
]


class Runner:
    def __init__(self, args):
        try:
            import torch
            from diffusers import DDIMScheduler
            from transformers import T5EncoderModel, T5Tokenizer
            from cogvideox.models.transformer3d import CogVideoXTransformer3DModel
            from cogvideox.models.autoencoder_magvit import AutoencoderKLCogVideoX
            from cogvideox.pipeline.pipeline_cogvideox import CogVideoX_Fun_Pipeline
            from cogvideox.pipeline.pipeline_cogvideox_inpaint import CogVideoX_Fun_Pipeline_Inpaint
            from cogvideox.utils.lora_utils import merge_lora
            from cogvideox.utils.utils import get_image_to_video_latent
        except ImportError as e:
            raise RuntimeError(
                'run_months.py needs torch, diffusers, and transformers; '
                'install the inference environment on the GPU server first.'
            ) from e
        self.torch = torch
        self.DDIMScheduler = DDIMScheduler
        self.T5EncoderModel = T5EncoderModel
        self.T5Tokenizer = T5Tokenizer
        self.CogVideoXTransformer3DModel = CogVideoXTransformer3DModel
        self.AutoencoderKLCogVideoX = AutoencoderKLCogVideoX
        self.CogVideoX_Fun_Pipeline = CogVideoX_Fun_Pipeline
        self.CogVideoX_Fun_Pipeline_Inpaint = CogVideoX_Fun_Pipeline_Inpaint
        self.merge_lora = merge_lora
        self.get_image_to_video_latent = get_image_to_video_latent
        self.args = args
        dt = torch.bfloat16
        tr = self.CogVideoXTransformer3DModel.from_pretrained_2d(MODEL, subfolder='transformer',
                                                            low_cpu_mem_usage=True).to(dt)
        vae = self.AutoencoderKLCogVideoX.from_pretrained(MODEL, subfolder='vae').to(dt)
        te = self.T5EncoderModel.from_pretrained(MODEL, subfolder='text_encoder', torch_dtype=dt)
        tok = self.T5Tokenizer.from_pretrained(MODEL, subfolder='tokenizer')
        sch = self.DDIMScheduler.from_pretrained(MODEL, subfolder='scheduler')
        cls = (self.CogVideoX_Fun_Pipeline_Inpaint
               if tr.config.in_channels != vae.config.latent_channels else self.CogVideoX_Fun_Pipeline)
        pipe = cls.from_pretrained(MODEL, vae=vae, text_encoder=te, tokenizer=tok,
                                   transformer=tr, scheduler=sch, torch_dtype=dt)
        if os.environ.get('VTILE', '1') == '1':
            pipe.vae.enable_tiling()
            print('[vae] tiling on', flush=True)
        # 必须先 merge LoRA 再挂 offload，否则参数已是 meta 张量，merge 会失败
        self.pipe = self.merge_lora(pipe, LORA, 0.55)
        if os.environ.get('SEQOFF', '0') == '1':
            self.pipe.enable_sequential_cpu_offload()
            print('[offload] sequential', flush=True)
        else:
            self.pipe.enable_model_cpu_offload()
        self.ncall = 0
        print('[pipe] ready  %dx%d' % (S, S), flush=True)

    def _p(self, im, name):
        """get_image_to_video_latent 只认路径；文件名带 pid，多进程并行不会互相覆盖"""
        if im is None:
            return None
        p = os.path.join(tempfile.gettempdir(), '_cd2k_%s_%d_%d.png' % (name, os.getpid(), self.ncall))
        im.convert('RGB').resize((S, S), Image.LANCZOS).save(p)
        return p

    def gen(self, start_img, end_img, n, tag, ijepa_feat=None):
        iv, ivm, _ = self.get_image_to_video_latent(self._p(start_img, 's'), self._p(end_img, 'e'),
                                               video_length=n, sample_size=[S, S])
        g = self.torch.Generator(device='cuda').manual_seed(self.args.seed)
        t0 = time.time()
        with self.torch.no_grad():
            if ijepa_feat is None:
                # 原有路径：纯文本 4096 维条件（与训练侧不一致，见 ijepa_cond.py docstring）
                s = self.pipe(P_INTERP, num_frames=n, negative_prompt=NEG, height=S, width=S,
                              generator=g, guidance_scale=6.0, num_inference_steps=self.args.steps,
                              video=iv, mask_video=ivm).videos
            else:
                # 复现训练侧的 3072 文本 + 1024 I-JEPA 拼接
                import ijepa_cond
                pos, neg = ijepa_cond.build_conditioned_embeds(
                    self.pipe, P_INTERP, NEG, ijepa_feat,
                    neg_mode=self.args.neg_ijepa, do_classifier_free_guidance=True)
                s = self.pipe(num_frames=n, height=S, width=S,
                              prompt_embeds=pos, negative_prompt_embeds=neg,
                              generator=g, guidance_scale=6.0, num_inference_steps=self.args.steps,
                              video=iv, mask_video=ivm).videos
        self.ncall += 1
        print('[call %d] %s n=%d -> %s  %.0fs  peak %.1fGB%s'
              % (self.ncall, tag, n, tuple(s.shape), time.time() - t0,
                 self.torch.cuda.max_memory_allocated() / 1e9,
                 '  [ijepa]' if ijepa_feat is not None else ''), flush=True)
        out = []
        for i in range(s.shape[2]):
            arr = (s[0, :, i].transpose(0, 1).transpose(1, 2).float().cpu().numpy() * 255
                   ).clip(0, 255).astype(np.uint8)
            out.append(Image.fromarray(arr))
        return out


def run_seg(R, seg):
    od = os.path.join(OUT, seg['name'])
    os.makedirs(od, exist_ok=True)
    im0 = Image.open(os.path.join(DATA, seg['a'] + '.png')).convert('RGB')
    im1 = Image.open(os.path.join(DATA, seg['b'] + '.png')).convert('RGB')

    # I-JEPA 条件：训练侧取每条样本自己的首帧 ⇒ 这里取起始锚点 seg['a']
    ijepa_feat = None
    if R.args.ijepa_feat_dir or R.args.ijepa_feat:
        import ijepa_cond
        p = ijepa_cond.resolve_ijepa_path(R.args.ijepa_feat, seg['a'], R.args.ijepa_feat_dir)
        if p is None:
            raise SystemExit(
                "未找到 %s 的 ijepa 特征（--ijepa-feat-dir %s / --ijepa-feat %s）。\n"
                "先用 tools/extract_ijepa.py --images %s.png --out <dir> 生成。"
                % (seg['a'], R.args.ijepa_feat_dir, R.args.ijepa_feat,
                   os.path.join(DATA, seg['a'])))
        ijepa_feat = ijepa_cond.load_ijepa_feature(p)
        print('[ijepa] %s <- %s' % (seg['name'], p), flush=True)

    frames = R.gen(im0, im1, seg['n'], seg['name'], ijepa_feat=ijepa_feat)
    for i, im in enumerate(frames):
        im.save(os.path.join(od, 'f%02d.png' % i))
    json.dump(seg, open(os.path.join(od, 'meta.json'), 'w'), indent=1)
    print('[save] %s %d frames -> %s' % (seg['name'], len(frames), od), flush=True)


def load_segments(path):
    """Load segment definitions from a JSON file.

    Expected format (list of objects, or {"segments": [...]}):
      [
        {"name": "seg1", "a": "img_a", "b": "img_b", "n": 45,
         "m0": "2024-02", "m1": "2024-05"}
      ]
    "a" / "b" are stems of PNG files under DATA_DIR.
    """
    with open(path, encoding='utf-8') as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = data.get('segments', [])
    segs = []
    for d in data:
        seg = dict(d)
        for key in ('name', 'a', 'b'):
            if key not in seg:
                raise SystemExit("segment entry missing %r in %s: %r" % (key, path, d))
        seg.setdefault('n', 45)
        seg.setdefault('m0', seg['a'])
        seg.setdefault('m1', seg['b'])
        segs.append(seg)
    if not segs:
        raise SystemExit("no segments found in %s" % path)
    return segs


def main():
    global S
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--jobs', default='', help='comma-separated segment names (default: all)')
    ap.add_argument('--segments', default=os.environ.get('SEGMENTS_JSON', ''),
                    help='JSON file with segment definitions (default: built-in Chengdu demo)')
    ap.add_argument('--steps', type=int, default=int(os.environ.get('STEPS', '50')))
    ap.add_argument('--seed', type=int, default=43)
    ap.add_argument('--size', type=int, default=S, help='square output size; also sets S')
    ap.add_argument('--ijepa-feat-dir', default=os.environ.get('IJEPA_FEAT_DIR', ''),
                    help='I-JEPA 特征目录；按 <起始锚点>.npy 查找。'
                         '正式训练的 LoRA 用了 jepa 条件，推理侧应启用此项。'
                         '但仓库现成的 _LORA_/…safetensors 是纯文本训练的测试权重，'
                         '不能拿它验证本路径。详见 scripts/inference/ijepa_cond.py 顶部说明')
    ap.add_argument('--ijepa-feat', default='',
                    help='显式指定单个特征文件（覆盖 --ijepa-feat-dir 的查找）')
    ap.add_argument('--neg-ijepa', default=os.environ.get('NEG_IJEPA', 'zeros'),
                    choices=['zeros', 'same', 'text-only'],
                    help='negative 分支的 ijepa 处理。训练时 loss 不用 CFG，故无先例；'
                         '论文那次用哪种本仓库无证据，默认 zeros')
    a = ap.parse_args()
    S = a.size
    if S % 16 != 0:
        raise SystemExit('--size must be a multiple of 16')

    if a.segments:
        segs = load_segments(a.segments)
    else:
        segs = _DEFAULT_SEGS
        if not a.jobs:
            a.jobs = ','.join(s['name'] for s in segs)

    want = [s.strip() for s in a.jobs.split(',') if s.strip()]
    if not want:
        want = [s['name'] for s in segs]

    # Verify input images exist before loading the model
    for seg in segs:
        if seg['name'] not in want:
            continue
        for key in ('a', 'b'):
            p = os.path.join(DATA, seg[key] + '.png')
            if not os.path.exists(p):
                raise SystemExit(
                    "anchor image not found: %s\n"
                    "Place a PNG named %s.png under %s (DATA_DIR), or adjust the "
                    "segment definition." % (p, seg[key], DATA))

    R = Runner(a)
    for seg in segs:
        if seg['name'] in want:
            run_seg(R, seg)
    print('ALL DONE calls=%d' % R.ncall, flush=True)


if __name__ == '__main__':
    main()
