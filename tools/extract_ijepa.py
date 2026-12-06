# -*- coding: utf-8 -*-
"""从 RingMo-World 的 WR-Model（I-JEPA ViT-L/16）权重提取条件特征。

用途
----
LoRA 训练时每条样本要带一个特征文件，由 `cogvideox/data/dataset_image_video.py`
读取 `data_info['jepa_path']`（回退 `vjepa_path`）；推理侧复现训练条件同样需要它
（见 `scripts/inference/ijepa_cond.py`）。本脚本把视频或图像逐帧过冻结的 WR 编码器，
产出该文件。

编码器架构
----------
本脚本从 checkpoint 的键名（必要时从 args/config/meta 配置）自动推断
``decoupled`` / ``hypergraph`` / ``num_frames``，构造与权重完全同构的编码器。
架构不一致时直接报错，不再用 ``strict=False`` 静默漏载时空与超图参数；
可用 ``--decoupled`` / ``--no-decoupled`` / ``--hypergraph`` / ``--no-hypergraph`` 覆盖。

meta 键名
---------
训练侧读 `data_info.get('jepa_path') or data_info['vjepa_path']`。本脚本写清单时
两个键都写，新旧清单都能读。

形状约定
--------
输出 npy 形状为 **[T, 196, 1024]**：

- 196 的来历：`configs/ringmoworld_v2_6m_8gpu.yaml` 里 crop_size=448、patch_size=16，
  故 448/16=28 → 28×28=784 个 token；再做 2×2 平均池化 → 14×14=196。
- 1024 是 `vit_large` 的 embed_dim。

该形状只在训练侧 `--enable_bucket` 开启时可用。

与训练侧的对应关系
------------------
    _jepa_all     = batch['jepa_values']                             # [Bv, T, 196, 1024]
    _start        = batch['start_idx']                               # [Bv]，clip 首帧在源视频里的下标
    jepa_features = _jepa_all[torch.arange(Bv), _start]              # [Bv, 196, 1024] 逐样本取帧
    jepa_features = F.pad(jepa_features, (0,0,0,30), "constant", 0)  # 196 → 226 token
    text_features = text_features[:, :, :3072]                       # T5 4096 维截到 3072
    prompt_embeds = torch.cat([text_features, jepa_features], -1)    # [B, 226, 4096]

逐样本取帧必须写 `[arange(Bv), _start]`，不能写 `[:, _start]` —— 后者是叉乘，
会得到 `[Bv, Bv, 196, 1024]`。

因此**本脚本必须产出覆盖整段源视频的特征**：训练侧随机取 clip 起点 `start_idx`，
按它逐样本取帧，`start_idx >= T` 会直接报错。所以 `--max-frames` 默认为 0（全片）。

用法
----
    # 视频
    python tools/extract_ijepa.py \
        --ckpt /path/to/jepa-latest.pth.tar \
        --meta /path/to/meta_train_512.json \
        --root /path/to/datasets \
        --out  /path/to/datasets/vjepa_feat \
        --meta-out /path/to/meta_train_512_jepa.json

    # 单张图像（推理侧给锚点 / 条件帧取特征）
    python tools/extract_ijepa.py \
        --ckpt /path/to/jepa-latest.pth.tar \
        --images a.png b.png \
        --out /path/to/feats
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def build_encoder(ijepa_dir: str, crop_size: int, decoupled: bool = False,
                  num_frames: int = 1, hypergraph: bool = False,
                  hypergraph_k: int = 8, hypergraph_chunk_size: int = 4096,
                  model_name: str = "vit_large"):
    """按 helper.init_model 的方式构造与检查点同架构的 vit_large。"""
    sys.path.insert(0, ijepa_dir)
    from src.models import vision_transformer as vit  # noqa: E402

    if model_name not in vit.__dict__:
        raise ValueError("unknown model_name %r" % model_name)
    model = vit.__dict__[model_name](
        img_size=[crop_size], patch_size=16, decoupled=decoupled,
        num_frames=num_frames, hypergraph=hypergraph,
        hypergraph_k=hypergraph_k, hypergraph_chunk_size=hypergraph_chunk_size)
    return model


def detect_architecture(ckpt_path: str, which: str):
    """从 checkpoint 的配置或键名推断编码器架构。"""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck[which]
    cfg = ck.get("args") or ck.get("config") or ck.get("meta") or {}
    if not isinstance(cfg, dict):
        cfg = {}

    def pick(key, default):
        for scope in (cfg, cfg.get("meta", {}), cfg.get("model", {}) if isinstance(cfg.get("model"), dict) else {}):
            if isinstance(scope, dict) and key in scope:
                return scope[key]
        return default

    decoupled = pick("decoupled", None)
    hypergraph = pick("hypergraph", None)
    num_frames = pick("num_frames", None)
    if decoupled is None:
        decoupled = any(".attn_t." in k for k in sd)
    if hypergraph is None:
        hypergraph = any("hypergraph_module." in k for k in sd)
    return {
        "decoupled": bool(decoupled),
        "hypergraph": bool(hypergraph),
        "num_frames": int(num_frames or 1),
        "hypergraph_k": int(pick("hypergraph_k", 8)),
        "hypergraph_chunk_size": int(pick("hypergraph_chunk_size", 4096)),
    }


def load_weights(model, ckpt_path: str, which: str):
    """严格加载：架构不一致时报错，不再用 strict=False 静默漏载。"""
    from src.helper import remap_state_dict  # noqa: E402

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = remap_state_dict(ck[which], model)
    if any(k.startswith("module.") for k in sd):
        sd = {k[len("module."):]: v for k, v in sd.items()}
    expected = model.state_dict()
    shaped = [k for k, v in sd.items()
              if k in expected and tuple(v.shape) != tuple(expected[k].shape)]
    if shaped:
        raise RuntimeError("检查点有 %d 个张量形状与模型不符，例如 %s" % (len(shaped), shaped[:3]))
    missing, unexpected = model.load_state_dict(sd, strict=False)

    new_tokens = ("attn_t.", "norm_t.", "hypergraph_module.")
    decoupled = bool(getattr(model, "decoupled", False))
    hypergraph = bool(getattr(model, "hypergraph", False))
    ckpt_decoupled = any(".attn_t." in k for k in ck[which])
    ckpt_hypergraph = any("hypergraph_module." in k for k in ck[which])

    if (decoupled and not ckpt_decoupled) or (hypergraph and not ckpt_hypergraph):
        raise RuntimeError(
            "检查点是普通 I-JEPA 架构，但提取器启用了 decoupled=%s / hypergraph=%s；"
            "新增参数 %d 个不在检查点中，拒绝提特征。"
            % (decoupled, hypergraph,
               len([k for k in missing if any(t in k for t in new_tokens)])))
    if ckpt_decoupled and not decoupled:
        raise RuntimeError("检查点含时空解耦参数，但提取器被构造为普通 ViT；请用 --decoupled。")
    if ckpt_hypergraph and not hypergraph:
        raise RuntimeError("检查点含超图参数，但提取器被构造为普通 ViT；请用 --hypergraph。")

    bad_missing = [k for k in missing if not any(t in k for t in new_tokens)]
    if bad_missing:
        raise RuntimeError("检查点缺少 %d 个必要参数，例如 %s" % (len(bad_missing), bad_missing[:5]))

    print(f"[权重] 来源键 {which}，epoch={ck.get('epoch')}，"
          f"架构 decoupled={decoupled} hypergraph={hypergraph} T={getattr(model, 'num_frames', 1)}，"
          f"缺失 {len(missing)}，多余 {len(unexpected)}")
    if missing:
        print("  缺失示例:", missing[:5])
    if unexpected:
        print("  多余示例:", unexpected[:5])
    return ck.get("epoch")


def read_frames(path: str, max_frames: int = 0):
    """顺序读帧；`max_frames <= 0` 表示读**全片**。

    **默认必须是全片**（改动后）：训练侧按 `start_idx` 取条件帧
    （`dataset_image_video.py` L277 随机取 clip 起点，`train_lora.py` L1605 逐样本取帧），
    所以特征必须覆盖该视频可能取到的**最大** `start_idx`。
    旧实现固定 `max_frames=49`，其理由「训练时用 `vjepa_values[:batch_video_length]` 截断
    且只取首帧」**已随本轮改动失效**（collate 不再截断；`start_idx >= T` 会直接 ValueError）。

    176 上现存的 500 个特征（`ab_data/vjepa_feat`）就是 49 帧口径（实测 T = 35~49，
    406 个恰为 49）。**用它们配长视频训练会在第一个 batch 报 ValueError**，
    必须重新提取全长特征。`--max-frames 49` 仅用于复现那一批旧特征。

    代价：UAV 视频动辄 600 帧，全片提取比 49 帧慢一个数量级，
    单条 npy 也从 ~19 MB 涨到 ~240 MB（float16, T=600）。
    """
    import av

    frames = []
    with av.open(path) as container:
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="rgb24"))
            if max_frames > 0 and len(frames) >= max_frames:
                break
    if not frames:
        raise RuntimeError("空视频")
    return np.stack(frames, 0)


def read_image(path: str):
    """读单张图像为 [1,H,W,3] uint8。"""
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"))[None]


@torch.no_grad()
def encode(model, frames: np.ndarray, crop_size: int, pool: int, batch: int,
           device: str) -> np.ndarray:
    """frames: [T,H,W,3] uint8 → [T, 196, 1024] float16。"""
    # ImageNet 归一化（ijepa src/transforms.py 的默认统计量）
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    x = torch.from_numpy(frames).permute(0, 3, 1, 2).float().div_(255.)
    x = F.interpolate(x, size=(crop_size, crop_size),
                      mode="bicubic", align_corners=False)

    feats = []
    for s in range(0, x.shape[0], batch):
        chunk = x[s:s + batch].to(device)
        chunk = (chunk - mean) / std
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tok = model(chunk)                    # [b, 784, 1024]
        tok = tok.float()
        b, n, d = tok.shape
        g = int(round(n ** 0.5))                  # 28
        tok = tok.view(b, g, g, d).permute(0, 3, 1, 2)
        tok = F.avg_pool2d(tok, pool)             # [b, 1024, 14, 14]
        tok = tok.flatten(2).transpose(1, 2)      # [b, 196, 1024]
        feats.append(tok.cpu())
    return torch.cat(feats, 0).numpy().astype(np.float16)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="WR-Model (iJEPA) checkpoint，含 target_encoder/encoder 键")
    ap.add_argument("--ijepa", default=os.path.join(_REPO, "external", "ijepa"),
                    help="iJEPA 代码目录（默认用仓库自带的 external/ijepa）")
    ap.add_argument("--which", default="target_encoder", choices=["target_encoder", "encoder"])
    ap.add_argument("--decoupled", action=argparse.BooleanOptionalAction, default=None,
                    help="是否启用时空解耦注意力；默认从 checkpoint 自动推断")
    ap.add_argument("--hypergraph", action=argparse.BooleanOptionalAction, default=None,
                    help="是否启用超图相关模块；默认从 checkpoint 自动推断")
    ap.add_argument("--num-frames", type=int, default=None,
                    help="编码器的帧数；默认从 checkpoint 配置推断，缺失时为 1")
    ap.add_argument("--hypergraph-k", type=int, default=None)
    ap.add_argument("--hypergraph-chunk-size", type=int, default=None)
    ap.add_argument("--meta", help="训练清单 JSON（每条含 file_path）；与 --images 二选一")
    ap.add_argument("--root", help="file_path 相对其解析的根目录")
    ap.add_argument("--images", nargs="+", help="直接给图像路径（推理侧单帧用）")
    ap.add_argument("--out", required=True, help="npy 输出目录")
    ap.add_argument("--meta-out", default=None,
                    help="写回带特征路径字段的新清单。"
                         "本脚本**同时写 jepa_path 与 vjepa_path 两个键**："
                         "dataset_image_video.py L257 先读 jepa_path、回退 vjepa_path，"
                         "176 既有清单用的是 vjepa_path，两个都写可兼容新旧清单。")
    ap.add_argument("--crop-size", type=int, default=448)
    ap.add_argument("--pool", type=int, default=2, help="token 网格池化倍数（2 → 196 token）")
    ap.add_argument("--batch", type=int, default=16, help="单次前向的帧数")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 条（调试用）")
    ap.add_argument("--max-frames", type=int, default=0,
                    help="每个视频最多读多少帧；0（默认）= 全片。"
                         "训练侧按 start_idx 取条件帧，必须全片覆盖；"
                         "只有要复现 176 现存那批 49 帧旧特征时才给 49。")
    ap.add_argument("--overwrite", action="store_true",
                    help="覆盖已存在的 npy。重新提取全长特征时**必须加**，"
                         "否则已存在的旧 npy（例如 176 上那批 49 帧口径的）会被全部跳过，"
                         "跑完还是旧特征、白跑一遍。")
    args = ap.parse_args()

    if bool(args.meta) == bool(args.images):
        raise SystemExit("--meta 与 --images 必须二选一")
    if args.meta and not args.root:
        raise SystemExit("--meta 需要同时给 --root")

    os.makedirs(args.out, exist_ok=True)

    arch = detect_architecture(args.ckpt, args.which)
    decoupled = arch["decoupled"] if args.decoupled is None else args.decoupled
    hypergraph = arch["hypergraph"] if args.hypergraph is None else args.hypergraph
    num_frames = arch["num_frames"] if args.num_frames is None else args.num_frames
    hypergraph_k = arch["hypergraph_k"] if args.hypergraph_k is None else args.hypergraph_k
    chunk_size = (arch["hypergraph_chunk_size"] if args.hypergraph_chunk_size is None
                  else args.hypergraph_chunk_size)
    print(f"[架构] 自动推断 decoupled={arch['decoupled']} "
          f"hypergraph={arch['hypergraph']} T={arch['num_frames']}；"
          f"实际使用 decoupled={decoupled} hypergraph={hypergraph} T={num_frames}")

    model = build_encoder(args.ijepa, args.crop_size, decoupled=decoupled,
                          num_frames=num_frames, hypergraph=hypergraph,
                          hypergraph_k=hypergraph_k, hypergraph_chunk_size=chunk_size)
    epoch = load_weights(model, args.ckpt, args.which)
    model.eval().to(args.device)
    for p in model.parameters():
        p.requires_grad_(False)

    # ---- 分支 A：直接给图像（推理侧） ----
    if args.images:
        for p in args.images:
            frames = read_image(p)
            feat = encode(model, frames, args.crop_size, args.pool,
                          args.batch, args.device)
            outp = os.path.join(args.out, os.path.splitext(os.path.basename(p))[0] + ".npy")
            np.save(outp, feat)
            print(f"[输出] {p} -> {outp}  {tuple(feat.shape)}  {feat.nbytes / 1e6:.1f}MB")
        print(f"[完成] {len(args.images)} 张图像，encoder={args.which}，epoch={epoch}")
        return 0

    # ---- 分支 B：训练清单（训练侧） ----
    items = json.load(open(args.meta, encoding="utf-8"))
    if args.limit:
        items = items[:args.limit]
    print(f"[输入] {len(items)} 条样本，encoder={args.which}，epoch={epoch}")

    t0 = time.time()
    done, skipped, overwritten = 0, [], 0
    for i, it in enumerate(items):
        rel = it["file_path"]
        vpath = os.path.join(args.root, rel)
        stem = os.path.splitext(os.path.basename(rel))[0]
        outp = os.path.join(args.out, stem + ".npy")
        # 键名两个都写：训练侧 dataset_image_video.py L257 先读 jepa_path、回退 vjepa_path；
        # 176 既有清单用的是 vjepa_path。推理侧命名用 ijepa。
        it["jepa_path"] = os.path.relpath(outp, args.root)
        it["vjepa_path"] = it["jepa_path"]

        if os.path.isfile(outp) and not args.overwrite:
            done += 1
            continue
        if not os.path.isfile(vpath):
            skipped.append(rel)
            continue

        if os.path.isfile(outp):
            overwritten += 1
        frames = read_frames(vpath, args.max_frames)        # [T,H,W,3] uint8
        feat = encode(model, frames, args.crop_size, args.pool,
                      args.batch, args.device)
        np.save(outp, feat)
        done += 1

        if (i + 1) % 20 == 0 or i + 1 == len(items):
            el = time.time() - t0
            print(f"  {i + 1}/{len(items)}  已用 {el:.0f}s  "
                  f"最近一条 {tuple(feat.shape)} {feat.nbytes / 1e6:.1f}MB")

    if args.meta_out:
        with open(args.meta_out, "w", encoding="utf-8") as f:
            json.dump(items, f, ensure_ascii=False, indent=1)
        print(f"[输出] 新 meta → {args.meta_out}")

    print(f"[完成] 成功 {done}（其中覆盖旧文件 {overwritten}），跳过 {len(skipped)}，"
          f"总耗时 {time.time() - t0:.0f}s")
    if skipped:
        print("  跳过示例:", skipped[:5])
    if not args.overwrite and args.max_frames == 0:
        print("  你用的是 --max-frames 0（全片）但**没有** --overwrite："
              "已存在的旧 npy 会被跳过，得到的仍是旧特征。\n"
              "     要重新提取全长特征，请加 --overwrite，或换一个空的 --out 目录。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
