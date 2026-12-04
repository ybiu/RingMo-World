# -*- coding: utf-8 -*-
r"""RS video prediction — CogVideoX-Fun + three-expert LoRA (RingMo-World).

两套预测协议，由 ``--protocol`` 选择：

``paper``（默认）
    输入 4 帧、预测 4 帧（``video_length=8``），256×256，每条序列 1 组。
    专家由 ``--routing motion-index``（默认）选择：Farneback 光流算 motion index，
    目标区内外各与 τ=0.7 比较一次。

``i2v512``
    输入 4 帧、预测 5 帧（``video_length=9``），512×512，32 帧 clip 划 4 组。
    专家由目录名 ``SOSB_512/ DOSB_512/ DODB_512/`` 选择（``--routing dirname``）。

目录布局（后缀跟随 ``build_i2v512.py --res``）：
  <DATA_DIR>/
    SOSB_256/<seq_id>/{1..8}.jpg     ← paper 协议（256²、8 帧）
    DOSB_256/<seq_id>/{1..8}.jpg
    DODB_256/<seq_id>/{1..8}.jpg
    SOSB_512/<seq_id>/{1..32}.jpg    ← i2v512 协议（512²、32 帧）
  （``--routing motion-index`` 时目录名只决定去哪儿找序列，不决定用哪个专家）

条件注入：训练喂的是 ``3072 文本 + 1024 I-JEPA`` 拼成的 4096 维 ``prompt_embeds``，
而 ``encode_prompt`` 产出的是纯文本 4096 维嵌入 —— 形状相同，因此必须显式传
``--ijepa-feat-dir``（特征由 ``scripts/preprocess/build_i2v512.py`` 构建）；
不传时脚本会拒绝运行，除非显式给 ``--allow-no-ijepa``。

Environment variables (all optional, fall back to argparse defaults):
  COGVIDEOX_FUN_ROOT   path to the CogVideoX-Fun repository (must be at commit 6c39567168)
  MODEL_DIR            path to CogVideoX-Fun-V1.1-2b-InP model directory
  LORA_PATH            path to trained LoRA checkpoint (.safetensors)
  DATA_DIR             root directory containing SOSB_512/ DOSB_512/ DODB_512/
  OUTDIR               output root (default: same as DATA_DIR)
  IJEPA_FEAT_DIR       directory of <seq_id>.npy I-JEPA features
  ROI_DIR              directory of <seq_id>.{png,jpg,npy} ROI masks

Usage:
  # paper 协议（默认）：4 入 4 出、256²、motion index 路由
  python scripts/inference/run_prediction.py \\
      --ckpt /path/to/lora.safetensors --num-experts 3 \\
      --ijepa-feat-dir /path/to/vjepa --roi-dir /path/to/roi

  # i2v512 协议：4 入 5 出、512²、按目录名路由
  python scripts/inference/run_prediction.py --protocol i2v512 --routing dirname \\
      --ckpt /path/to/lora.safetensors --num-experts 3 --ijepa-feat-dir /path/to/vjepa

  # 基座模型（不加载 LoRA），用于对照
  python scripts/inference/run_prediction.py --no-lora --tag base --allow-no-ijepa
"""

import argparse
import glob
import os
import sys
import zlib

import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# CogVideoX-Fun imports — resolved via COGVIDEOX_FUN_ROOT
# ---------------------------------------------------------------------------
_FUN_ROOT = os.environ.get("COGVIDEOX_FUN_ROOT", "")
if _FUN_ROOT and _FUN_ROOT not in sys.path:
    sys.path.insert(0, _FUN_ROOT)
# ijepa_cond 与本文件同目录
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import torch
    from diffusers import DDIMScheduler
    from transformers import T5EncoderModel, T5Tokenizer
    from cogvideox.models.autoencoder_magvit import AutoencoderKLCogVideoX
    from cogvideox.models.transformer3d import CogVideoXTransformer3DModel
    from cogvideox.pipeline.pipeline_cogvideox_inpaint import CogVideoX_Fun_Pipeline_Inpaint
    from cogvideox.utils.lora_utils import create_network
    from cogvideox.utils.utils import get_image_to_video_latent, save_videos_grid
except ImportError as e:
    raise SystemExit(
        "run_prediction.py requires torch, diffusers, transformers, and CogVideoX-Fun. "
        "Set COGVIDEOX_FUN_ROOT and install the GPU inference environment first.\n"
        f"Original error: {e}"
    )

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
_DEFAULT_MODEL = os.environ.get(
    "MODEL_DIR",
    os.path.join(_FUN_ROOT or ".", "models/Diffusion_Transformer/CogVideoX-Fun-V1.1-2b-InP"),
)
_DEFAULT_LORA = os.environ.get("LORA_PATH", "")
_DEFAULT_DATA = os.environ.get("DATA_DIR", "")
_DEFAULT_OUT = os.environ.get("OUTDIR", "")

PROMPT = (
    "Predict the next frame of the video. The video is of high quality, and the view is "
    "very clear. High quality, masterpiece, best quality, highres, ultra-detailed, fantastic."
)
NEG = (
    "The video is not of a high quality, it has a low resolution. Watermark present in each "
    "frame. The background is solid. Strange body and strange trajectory. Distortion."
)

# Regime label → LoRA expert index (matches training order)
REGIME2IDX = {"SOSB": 0, "DOSB": 1, "DODB": 2}

# --------------------------------------------------------------------------- #
# 协议常量
#
# paper（默认）：
#   「The model takes 4 starting frames as input and predicts the next 4 frames in a
#    single forward pass.」「All frames are resized to 256×256.」
#   ⇒ N_COND=4、预测 4 帧、VIDEO_LEN=8、size=256。
#   数据侧：ERA 滑窗 40、每窗均匀采 8 帧、前 4 帧输入后 4 帧真值、4415/1250/2918。
#
# i2v512（需显式 --protocol i2v512）：
#   4 条件 + 5 预测（VIDEO_LEN=9）、512²、32 帧 clip 划 4 组、
#   300 序列 → 240 train / 60 test。
# --------------------------------------------------------------------------- #
PROTOCOLS = {
    "paper":   {"n_cond": 4, "n_pred": 4, "video_len": 8, "size": 256,
                "group_stride": 8, "n_groups": 1},
    "i2v512":  {"n_cond": 4, "n_pred": 5, "video_len": 9, "size": 512,
                "group_stride": 8, "n_groups": 4},
}

N_COND = 4          # 两种协议都是 4 帧条件
VIDEO_LEN = 8       # 默认 paper 协议；main() 会按 --protocol 覆盖
N_GROUPS = 1        # paper 协议每条序列 1 组（8 帧 = 4 入 + 4 出）
GROUP_STRIDE = 8


# ---------------------------------------------------------------------------
# Pipeline helpers
# ---------------------------------------------------------------------------

def build_pipeline(model_dir: str, dtype=torch.bfloat16) -> CogVideoX_Fun_Pipeline_Inpaint:
    # The 2b-InP transformer checkpoint is stored in 2D format: it must be
    # loaded with from_pretrained_2d (same as run_months.py), otherwise
    # from_pretrained fails to map the weights.
    transformer = CogVideoXTransformer3DModel.from_pretrained_2d(
        model_dir, subfolder="transformer", low_cpu_mem_usage=True).to(dtype)
    vae = AutoencoderKLCogVideoX.from_pretrained(
        model_dir, subfolder="vae", torch_dtype=dtype)
    text_encoder = T5EncoderModel.from_pretrained(
        model_dir, subfolder="text_encoder", torch_dtype=dtype)
    tokenizer = T5Tokenizer.from_pretrained(model_dir, subfolder="tokenizer")
    scheduler = DDIMScheduler.from_pretrained(model_dir, subfolder="scheduler")
    pipe = CogVideoX_Fun_Pipeline_Inpaint.from_pretrained(
        model_dir, vae=vae, text_encoder=text_encoder, tokenizer=tokenizer,
        transformer=transformer, scheduler=scheduler, torch_dtype=dtype,
    )
    pipe = pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def _count_nonzero_lora_up(net) -> int:
    """统计 lora_up 非零的模块数 —— 用来判断权重是否**真的**加载进去了。

    比比对键名更可靠：lora_utils L68 把 lora_up 零初始化，所以「什么都没加载」时
    所有 lora_up 仍是 0，LoRA 增量恒为 0，**输出严格等于基座模型且不会报错**。
    这个检查对键名约定、rank 不匹配、strict=False 静默丢弃都有效。
    """
    n = 0
    for name, p in net.named_parameters():
        if name.endswith("lora_up.weight") and p.detach().abs().sum().item() > 0:
            n += 1
    return n


def attach_lora(pipe, ckpt: str, num_experts: int, rank, alpha,
                lora_weight: float, device: str = "cuda"):
    """Attach a multi-expert LoRA to the pipeline.

    The checkpoint stores one LoRA per expert with key prefixes expert0./expert1./expert2.
    Each expert is materialised as its own network; the active one gets the full
    multiplier and the rest are set to 0, so only one expert contributes per forward pass.

    rank / alpha 一律**从 ckpt 反推**（`lora_down.weight.shape[0]` 与 `.alpha`），
    调用方显式传入的值只用于交叉校验：不一致就报错，因为 rank 不匹配时
    `load_state_dict(..., strict=False)` 会静默丢弃全部权重。
    """
    from cogvideox.utils.lora_experts import MultiExpertLoRA, inspect_lora_checkpoint

    info = inspect_lora_checkpoint(ckpt)
    print("[lora] ckpt=%s  键数=%d" % (ckpt, info["total_keys"]), flush=True)
    print("[lora] 顶层前缀分布: %s" % (
        ", ".join("%s×%d" % (k, v) for k, v in info["prefixes"].most_common(10)) or "（空）"),
        flush=True)
    print("[lora] 反推 rank=%s alpha=%s  expert 前缀=%s" % (
        info["rank"], info["alpha"], info["expert_ids"] or "无"), flush=True)

    if info["rank"] is None:
        raise SystemExit(
            "无法从 %s 反推 rank：没找到任何 *.lora_down.weight 键。顶层前缀：%s"
            % (ckpt, dict(info["prefixes"])))
    if rank is not None and int(rank) != int(info["rank"]):
        raise SystemExit(
            "--rank=%s 与 ckpt 反推的 rank=%d 不一致。rank 必须与 ckpt 一致，"
            "否则 load_state_dict(strict=False) 会静默丢弃全部权重。"
            "请去掉 --rank（自动反推）或改成 %d。" % (rank, info["rank"], info["rank"]))
    if alpha is not None and info["alpha"] is not None and abs(float(alpha) - info["alpha"]) > 1e-6:
        raise SystemExit(
            "--alpha=%s 与 ckpt 反推的 alpha=%g 不一致。请去掉 --alpha（自动反推）或改成 %g。"
            % (alpha, info["alpha"], info["alpha"]))
    rank = int(info["rank"])
    alpha = info["alpha"] if info["alpha"] is not None else (
        float(alpha) if alpha is not None else float(rank))

    if num_experts > 1 and not info["has_expert"]:
        raise SystemExit(
            "--num-experts=%d，但 ckpt 里没有任何 expertN. 前缀（顶层前缀：%s）。\n"
            "这是一个**单专家** LoRA：MultiExpertLoRA.load_weights 会加载 0 个键而不报错，"
            "lora_up 零初始化 ⇒ 输出等于基座模型。请改用 --num-experts 1。"
            % (num_experts, dict(info["prefixes"])))
    if num_experts > 1 and info["expert_ids"] and max(info["expert_ids"]) >= num_experts:
        raise SystemExit(
            "--num-experts=%d，但 ckpt 含 expert%s. —— 专家数不够。"
            % (num_experts, info["expert_ids"]))

    nets = []
    for i in range(num_experts):
        net = create_network(
            1.0, rank, alpha, pipe.text_encoder, pipe.transformer,
            neuron_dropout=None, add_lora_in_attn_temporal=True)
        net.apply_to(pipe.text_encoder, pipe.transformer, False, True)
        net.set_multiplier(1.0 if i == 0 else 0.0)
        nets.append(net)
    if len(nets) > 1:
        net = MultiExpertLoRA(nets)
        # 本仓库改过的版本：返回真正加载的键数（0 表示什么都没加载）。
        loaded = net.load_weights(ckpt)
    else:
        # 单专家路径走上游 lora_utils.LoRANetwork.load_weights，它 L283-284
        # `return self.load_state_dict(weights_sd, False)` ⇒ 返回的是 _IncompatibleKeys，
        # 返回的是 _IncompatibleKeys 而非键数，这里换算成实际加载的键数：
        # ckpt 总键数 − unexpected_keys（ckpt 有但网络没有）。
        net = nets[0]
        ret = net.load_weights(ckpt)
        unexpected = list(getattr(ret, "unexpected_keys", None) or [])
        loaded = int(info["total_keys"]) - len(unexpected)
        if unexpected:
            print("[lora] ckpt 有 %d 个键在网络中找不到（前 3 个：%s）"
                  % (len(unexpected), unexpected[:3]), flush=True)

    nz = _count_nonzero_lora_up(net)
    if nz == 0:
        raise SystemExit(
            "LoRA 权重**一个都没加载**（实际加载 %s 个键，lora_up 全为 0）。\n"
            "这会让输出严格等于基座模型且不报错。检查：ckpt 的键前缀/rank 是否与 "
            "--num-experts %d / rank %d 匹配；顶层前缀：%s"
            % (loaded, num_experts, rank, dict(info["prefixes"])))
    print("[lora] 已加载 %s 个键，lora_up 非零模块 %d 个" % (loaded, nz), flush=True)

    net.to(device)
    if len(nets) == 1:
        net.set_multiplier(lora_weight)
    return net


def select_expert(net, regime: str, lora_weight: float) -> None:
    """Activate the LoRA expert that matches the sequence regime."""
    from cogvideox.utils.lora_experts import MultiExpertLoRA

    if not isinstance(net, MultiExpertLoRA):
        return
    want = REGIME2IDX.get(regime, 0)
    net.set_active(want)
    if net.active != want:
        raise RuntimeError("expert routing failed for regime %s" % regime)
    # set_active sets the active expert to 1.0; scale to the paper's lora_weight
    for j, n in enumerate(net.networks):
        n.set_multiplier(lora_weight if j == want else 0.0)


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def run_sequence(pipe, net, seq_dir: str, out_dir: str, regime: str,
                 args, prompt_embeds, negative_embeds) -> int:
    """对一条序列跑完所有预测组，返回完成的组数。

    协议由 ``args.protocol`` 决定（见模块顶部 ``PROTOCOLS``）：
    ``paper`` = 4 帧入 → 4 帧出、256²、每条序列 1 组（帧 1..4 条件，5..8 真值）；
    ``i2v512`` = 4 条件 + 5 预测、512²、32 帧 clip 划 4 组（group i 用 8i+1..8i+4）。
    """
    os.makedirs(out_dir, exist_ok=True)
    if net is not None:
        select_expert(net, regime, args.lora_weight)

    cfg = PROTOCOLS[args.protocol]
    n_cond = cfg["n_cond"]
    video_len = cfg["video_len"]
    n_groups = cfg["n_groups"]
    stride = cfg["group_stride"]

    # I-JEPA 特征：每条序列一个 [T,196,1024] npy；按 group 取其条件首帧。
    #
    # 特征缺失直接报错：训练侧喂的是 3072 文本 + 1024 I-JEPA 的 4096 维，
    #    而 encode_prompt 给的是纯文本 4096 维 —— 维度相同，不报错但条件是错的。
    #    过去这里只 print 一行就继续跑，会让一次 run 里混着「有条件」和「无条件」的序列。
    #    现在默认直接失败；确实要跑纯文本对照实验时显式给 --allow-no-ijepa。
    feat_path = None
    if args.ijepa_feat_dir:
        cand = os.path.join(args.ijepa_feat_dir, os.path.basename(seq_dir) + ".npy")
        if os.path.isfile(cand):
            feat_path = cand
        elif args.allow_no_ijepa:
            print("  [ijepa] 缺少 %s —— 按 --allow-no-ijepa 回退纯文本条件" % cand, flush=True)
        else:
            raise SystemExit(
                "缺少 JEPA 特征：%s\n"
                "run_prediction.py 需要每条序列一个 <seq_id>.npy（形状 [T,196,1024]），"
                "且 T 必须覆盖到最后一个组的条件帧（本协议下标 %d）。\n"
                "本仓库的对应物是 scripts/preprocess/build_i2v512.py（用同一个 np.linspace "
                "同步重采样帧与特征）。\n"
                "若只想跑纯文本条件的对照实验，加 --allow-no-ijepa（结果与训练不一致）。"
                % (cand, stride * (n_groups - 1)))
    elif not args.allow_no_ijepa:
        raise SystemExit(
            "未给 --ijepa-feat-dir：推理将使用纯文本 4096 维条件，与训练侧"
            "（3072 文本 + 1024 I-JEPA）不一致。\n"
            "请给 --ijepa-feat-dir，或显式加 --allow-no-ijepa 跑对照实验。")

    done = 0
    for group in range(n_groups):
        out_path = os.path.join(out_dir, "predict_%d.mp4" % group)
        if os.path.exists(out_path):
            done += 1
            continue

        # Frames are 1-indexed: group i uses frames stride*i+1 … stride*i+n_cond
        frame_paths = [
            os.path.join(seq_dir, "%d.jpg" % (stride * group + k))
            for k in range(1, n_cond + 1)
        ]
        if not all(os.path.exists(p) for p in frame_paths):
            print("  skipping group %d — missing frames in %s" % (group, seq_dir))
            continue
        imgs = [Image.open(p).convert("RGB") for p in frame_paths]

        # 条件嵌入：启用 ijepa 时按训练侧拼接（3072 文本 + 1024 I-JEPA），
        # 且每个 group 用自己的条件首帧（1-indexed stride*group+1 → 0-indexed stride*group）。
        # 用 splice_ijepa 而非 build_conditioned_embeds：main 已把 T5 移到 CPU，
        # 重新 encode_prompt 会触发 input_ids(cuda) 与权重(cpu) 的 device 不匹配。
        pos, neg = prompt_embeds, negative_embeds
        if feat_path is not None:
            import ijepa_cond
            feat = ijepa_cond.load_ijepa_feature(feat_path, frame=stride * group)
            pos, neg = ijepa_cond.splice_ijepa(
                prompt_embeds, negative_embeds, feat, neg_mode=args.neg_ijepa)

        # Per-sequence deterministic seed so results are reproducible across runs
        seed = (args.seed * 100000
                + zlib.crc32(os.path.basename(seq_dir).encode()) % 9973 * 10
                + group)
        generator = torch.Generator(device="cuda").manual_seed(seed)

        input_video, input_video_mask, _ = get_image_to_video_latent(
            imgs, None,
            video_length=video_len,
            sample_size=[args.size, args.size],
        )
        with torch.no_grad():
            sample = pipe(
                prompt_embeds=pos,
                negative_prompt_embeds=neg,
                num_frames=video_len,
                height=args.size,
                width=args.size,
                generator=generator,
                guidance_scale=args.cfg,
                num_inference_steps=args.steps,
                video=input_video,
                mask_video=input_video_mask,
            ).videos
        save_videos_grid(sample, out_path, fps=1)
        done += 1
    return done


def _route_by_motion_index(seq_dir: str, seq_id: str, cfg: dict, args):
    """按 motion index 选专家，返回 ``(regime, mi_target, mi_bg)``。

    口径：
    - ``Method.tex`` L174：Farneback（4 层金字塔 / 21×21 窗 / 5 次迭代 / poly_n=5 / σ=1.2），
      index = 掩码内外 mean|F| / 10 px，clip 到 [0,1]，阈值 0.7。
    - ``Method.tex`` L179：推理时同样用**可用输入帧**算 index 选专家，无 learned gating。
    - ``Experiment.tex`` L21：ROI 是任务输入，路由只在给定区域上算。

    只用**条件帧**（前 ``n_cond`` 帧）算 —— 预测帧还不存在，这与 L179 的
    「computed from the available input frames」一致。
    """
    import motion_router

    cond_idx = list(range(1, cfg["n_cond"] + 1))

    roi = None
    if args.roi_dir:
        for ext in (".png", ".jpg", ".npy"):
            cand = os.path.join(args.roi_dir, seq_id + ext)
            if os.path.isfile(cand):
                # 形状稍后由 route_sequence_dir 内部按首帧对齐
                roi = cand
                break
        else:
            raise SystemExit(
                "缺少 ROI 掩码：%s/%s.{png,jpg,npy}\n"
                "motion index 只在给定区域上算。\n"
                "若确实要按整幅画面算，去掉 --roi-dir（此时 mi_bg 恒 0 ⇒ 只会得到 SOSB/DOSB）。"
                % (args.roi_dir, seq_id))

    if roi is not None:
        import cv2
        first = None
        for ext in (".jpg", ".png", ".jpeg"):
            p = os.path.join(seq_dir, "1%s" % ext)
            if os.path.isfile(p):
                first = cv2.imread(p)
                break
        if first is None:
            raise SystemExit("缺少首帧 1.jpg/1.png：%s" % seq_dir)
        roi = motion_router.load_roi_mask(roi, first.shape[:2])

    return motion_router.route_sequence_dir(seq_dir, cond_idx, roi_mask=roi)


def main():
    ap = argparse.ArgumentParser(
        description="RS video prediction with three-expert LoRA routing. "
                    "默认 --protocol paper：4 帧入 → 4 帧出、256²。")
    ap.add_argument("--protocol", default="paper", choices=sorted(PROTOCOLS),
                    help="paper（默认）= 4 帧入 → 4 帧出、256²、每序列 1 组；"
                         "i2v512 = 4 条件 + 5 预测、512²、32 帧 clip 划 4 组")
    ap.add_argument("--model-dir", default=_DEFAULT_MODEL,
                    help="CogVideoX-Fun-V1.1-2b-InP model directory")
    ap.add_argument("--ckpt", default=_DEFAULT_LORA,
                    help="trained multi-expert LoRA checkpoint (.safetensors)")
    ap.add_argument("--num-experts", type=int, default=3,
                    help="number of LoRA experts in the checkpoint (3 for SOSB/DOSB/DODB). "
                         "传 >1 但 ckpt 没有 expertN. 前缀会直接报错（否则会静默加载 0 个权重）")
    ap.add_argument("--rank", type=int, default=None,
                    help="LoRA rank。默认从 ckpt 的 lora_down.weight.shape[0] 反推；"
                         "显式给出且与 ckpt 不一致会报错。"
                         "默认 256")
    ap.add_argument("--alpha", type=float, default=None,
                    help="LoRA alpha。默认从 ckpt 的 *.alpha 张量反推；显式给出且不一致会报错")
    ap.add_argument("--lora-weight", type=float, default=0.55,
                    help="multiplier applied to the active expert")
    ap.add_argument("--no-lora", action="store_true",
                    help="run the base model without LoRA (ablation)")
    ap.add_argument("--tag", default="expert3", help="output subdirectory tag")
    ap.add_argument("--data-root", default=_DEFAULT_DATA, required=not _DEFAULT_DATA,
                    help="root containing <REGIME>_512/ sequence folders")
    ap.add_argument("--out-root", default=_DEFAULT_OUT or None,
                    help="output root (default: <data-root>/pred/<tag>)")
    ap.add_argument("--size", type=int, default=None,
                    help="frame size (square)。默认取协议值：paper=256、i2v512=512")
    ap.add_argument("--steps", type=int, default=50, help="DDIM sampling steps")
    ap.add_argument("--cfg", type=float, default=6.0, help="guidance scale")
    ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--limit", type=int, default=0,
                    help="max sequences per regime, 0 = all")
    ap.add_argument("--ijepa-feat-dir", default=os.environ.get("IJEPA_FEAT_DIR", ""),
                    help="I-JEPA 特征目录；按 <seq_id>.npy 查找（形状 [T,196,1024]）。"
                         "特征由 scripts/preprocess/build_i2v512.py 与帧同步重采样产出")
    ap.add_argument("--allow-no-ijepa", action="store_true",
                    help="允许缺失/不传 JEPA 特征而回退纯文本 4096 维条件。"
                         "改用纯文本条件，仅供对照实验")
    ap.add_argument("--neg-ijepa", default=os.environ.get("NEG_IJEPA", "zeros"),
                    choices=["zeros", "same", "text-only"],
                    help="negative 分支的 ijepa 处理。训练时 loss 不用 CFG，故无先例；"
                         "默认 zeros")
    # ---- 专家路由 ----
    ap.add_argument("--routing", default="motion-index",
                    choices=["motion-index", "dirname"],
                    help="专家选择方式。motion-index（默认）= Farneback 光流算 "
                         "motion index，掩码内外各比一次 τ=0.7；"
                         "dirname = 按目录名 SOSB_512/DOSB_512/DODB_512")
    ap.add_argument("--roi-dir", default=os.environ.get("ROI_DIR", ""),
                    help="ROI 掩码目录，按 <seq_id>.{png,jpg,npy} 查找（灰度 >127 视为目标）。"
                         "motion index 只在给定区域上算；掩码需自备。"
                         "不给 --roi-dir 时改用光流阈值派生掩码。"
                         "跟踪/插帧标注（tracking or interpolation annotations），"
                         "本仓库不生成。缺掩码会直接报错；"
                         "不给则按整幅画面算（此时 mi_bg 恒 0 ⇒ 只会得到 SOSB/DOSB）")
    args = ap.parse_args()

    cfg = PROTOCOLS[args.protocol]
    if args.size is None:
        args.size = cfg["size"]

    if not args.no_lora and not args.ckpt:
        raise SystemExit("either --ckpt or --no-lora is required")

    out_root = args.out_root or os.path.join(args.data_root, "pred", args.tag)
    os.makedirs(out_root, exist_ok=True)

    print("[init] protocol=%s (cond=%d pred=%d len=%d groups=%d) model=%s size=%d steps=%d cfg=%.1f"
          % (args.protocol, cfg["n_cond"], cfg["n_pred"], cfg["video_len"],
             cfg["n_groups"], args.model_dir, args.size, args.steps, args.cfg), flush=True)
    pipe = build_pipeline(args.model_dir)

    net = None
    if not args.no_lora:
        # attach_lora 内部已打印前缀分布 / 反推的 rank-alpha / 实际加载键数，并做零加载校验
        net = attach_lora(pipe, args.ckpt, args.num_experts,
                          args.rank, args.alpha, args.lora_weight)

    # Encode the shared prompt once, then move T5 to CPU to free VRAM for
    # the transformer and VAE decode (needed on 24 GB GPUs).
    with torch.no_grad():
        prompt_embeds, negative_embeds = pipe.encode_prompt(
            PROMPT, NEG, do_classifier_free_guidance=True,
            num_videos_per_prompt=1, device="cuda", dtype=torch.bfloat16)
    pipe.text_encoder.to("cpu")
    torch.cuda.empty_cache()
    # Pin the execution device to cuda: with T5 on CPU, diffusers resolves
    # pipe.device to cpu and randn_tensor then fails with a cuda generator.
    _cls = type(pipe)
    if not getattr(_cls, "_device_pinned", False):
        _cls.device = property(lambda self: torch.device("cuda"))
        _cls._execution_device = property(lambda self: torch.device("cuda"))
        _cls._device_pinned = True
    print("[prompt] encoded %s, T5 moved off GPU" % (tuple(prompt_embeds.shape),), flush=True)

    # Collect sequences: <REGIME>_<RES>/<seq>（build_i2v512.py 的目录后缀跟随 --res）
    # 不能硬编码 *_512：--res 256 的数据落成 <REGIME>_256，硬编码会一条都扫不到。
    regime_dirs = sorted(glob.glob(os.path.join(args.data_root, "*_[0-9]*")))
    if not regime_dirs:
        raise SystemExit(
            "No <REGIME>_<RES> directories found under %s.\n"
            "Expected layout: SOSB_256/<seq_id>/{1..8}.jpg  (or SOSB_512/ for i2v512)\n"
            "produced by scripts/preprocess/build_i2v512.py (--res controls the suffix)."
            % args.data_root
        )

    cfg = PROTOCOLS[args.protocol]
    n_cond = cfg["n_cond"]

    total_done = 0
    for regime_dir in regime_dirs:
        # 目录名形如 SOSB_512 / SOSB_256 —— 去掉末尾的 _<数字> 得到 regime。
        base = os.path.basename(regime_dir)
        dir_regime = base.rsplit("_", 1)[0] if "_" in base else base
        seq_dirs = sorted(glob.glob(os.path.join(regime_dir, "*")))
        if args.limit:
            seq_dirs = seq_dirs[:args.limit]
        print("[regime-dir] %s (%s)  %d sequences" % (dir_regime, base, len(seq_dirs)), flush=True)

        for seq_dir in seq_dirs:
            if not os.path.isdir(seq_dir):
                continue
            seq_id = os.path.basename(seq_dir)

            # ---- 专家路由 ----
            if args.routing == "dirname":
                regime = dir_regime
            else:
                # 论文 Method.tex L174/L179：用输入帧算 motion index 选专家。
                regime, mi_t, mi_b = _route_by_motion_index(
                    seq_dir, seq_id, cfg, args)
                if regime is None:
                    print("  [%s] motion index 落在未实例化组合"
                          "（目标静止+背景位移，mi_target=%.3f mi_bg=%.3f）—— 跳过"
                          % (seq_id, mi_t, mi_b), flush=True)
                    continue

            out_dir = os.path.join(out_root, os.path.basename(regime_dir), seq_id)
            done = run_sequence(pipe, net, seq_dir, out_dir, regime,
                                args, prompt_embeds, negative_embeds)
            total_done += done
            print("  [%s→%s] %s — %d groups done"
                  % (dir_regime, regime, seq_id, done), flush=True)

    print("[done] total=%d" % total_done, flush=True)


if __name__ == "__main__":
    main()

