# -*- coding: utf-8 -*-
"""训练前预检：meta 清单里每条样本都必须带可用的 I-JEPA 特征路径。

检查内容
--------
1. **特征路径**：训练侧读 `data_info.get('jepa_path') or data_info['vjepa_path']`，
   两个键都缺会在第一个 batch 抛 KeyError；文件不存在同样会抛。
2. **特征形状**：必须是 `[T, 196, 1024]`。
3. **帧数覆盖**：训练侧按 `start_idx` 逐样本取条件帧，`start_idx >= T` 会直接报错，
   因此 T 必须覆盖源视频全长。工具会打印 T 分布。
4. **``--tokenizer_max_length``**：特征被硬编码 pad 到 226 token，与该参数无关，
   所以该参数必须也是 226，否则 `torch.cat(dim=-1)` 会因 token 数不等报错。

这些失败原本发生在 DataLoader 里，报错是裸的 KeyError / ValueError，要等训练跑起来
才暴露。本工具把检查提前到启动前，并给出可操作的提示。

用法
----
    python tools/check_jepa_meta.py --meta <meta.json> --root <data_root> \
        --tokenizer-max-length 226
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", required=True, help="训练清单 JSON")
    ap.add_argument("--root", default="", help="特征路径相对其解析的根目录（给则查文件存在）")
    ap.add_argument("--no-file-check", action="store_true", help="只查字段，不查 npy 是否存在")
    ap.add_argument("--tokenizer-max-length", type=int, default=226,
                    help="launcher 传给 train_lora.py 的 --tokenizer_max_length（默认 226）")
    ap.add_argument("--limit", type=int, default=0, help="只查前 N 条（调试用）")
    args = ap.parse_args()

    problems = []

    # ---- 1) tokenizer_max_length 必须 226 ----
    if args.tokenizer_max_length != 226:
        problems.append(
            "--tokenizer_max_length=%d 不是 226。\n"
            "  train_lora.py L1612 把 jepa 特征硬编码 pad 到 226 token，与该参数无关；\n"
            "  文本侧 token 数必须同样是 226，否则 torch.cat(dim=-1) 会因 196 vs 226 报 RuntimeError。\n"
            "  请从 launcher 里删掉 --tokenizer_max_length（默认即 226）或改成 226。"
            % args.tokenizer_max_length)

    # ---- 2) meta 可读 ----
    if not os.path.isfile(args.meta):
        print("[预检失败] 找不到 meta：%s" % args.meta, file=sys.stderr)
        return 2
    try:
        with open(args.meta, encoding="utf-8") as f:
            items = json.load(f)
    except Exception as e:
        print("[预检失败] meta 不是合法 JSON：%s（%s）" % (args.meta, e), file=sys.stderr)
        return 2

    if isinstance(items, dict):
        items = items.get("data", items.get("items", []))
    if not isinstance(items, list) or not items:
        print("[预检失败] meta 里没有样本列表：%s" % args.meta, file=sys.stderr)
        return 2

    if args.limit:
        items = items[:args.limit]

    # ---- 3) 每条都要有 jepa_path / vjepa_path ----
    missing_field = []
    missing_file = []
    bad_shape = []
    t_values = []
    for i, it in enumerate(items):
        # dataset_image_video.py L257: data_info.get('jepa_path') or data_info['vjepa_path']
        # ⇒ 两个键任一存在即可；都没有才会在第一个 batch 抛 KeyError。
        p = None
        if isinstance(it, dict):
            p = it.get("jepa_path") or it.get("vjepa_path")
        if not p:
            missing_field.append(i)
            continue
        if args.no_file_check or not args.root:
            continue
        fp = p if os.path.isabs(p) else os.path.join(args.root, p)
        if not os.path.isfile(fp):
            missing_file.append((i, fp))
            continue
        # 形状/维度校验：必须是 [T,196,1024] 或 [196,1024]
        try:
            import numpy as np
            arr = np.load(fp, mmap_mode="r")
            if arr.ndim == 3 and arr.shape[1:] == (196, 1024):
                t_values.append(int(arr.shape[0]))
            elif arr.ndim == 2 and arr.shape == (196, 1024):
                t_values.append(1)
            else:
                bad_shape.append((i, fp, tuple(arr.shape)))
        except ImportError:
            pass          # 没装 numpy 就跳过形状校验
        except Exception as e:
            bad_shape.append((i, fp, "读取失败: %s" % e))

    if missing_field:
        problems.append(
            "有 %d 条样本既无 `jepa_path` 也无 `vjepa_path` 字段（前 5 个索引：%s）。\n"
            "  dataset_image_video.py L257 用 data_info.get('jepa_path') or data_info['vjepa_path']，\n"
            "  两个键都缺会在第一个 batch 抛 KeyError。\n"
            "  请改用带 jepa 的清单（如 meta_train_info_with_jepa.json），\n"
            "  或先用 tools/extract_ijepa.py 生成特征（它会同时写回 jepa_path 与 vjepa_path）。"
            % (len(missing_field), missing_field[:5]))

    if missing_file:
        problems.append(
            "有 %d 条样本的 jepa npy 文件不存在（前 3 条：%s）。\n"
            "  先跑 tools/extract_ijepa.py 生成特征。"
            % (len(missing_file), [p for _, p in missing_file[:3]]))

    if bad_shape:
        problems.append(
            "有 %d 个 npy 形状不是 [T,196,1024] / [196,1024]（前 3 个：%s）。\n"
            "  196 = 448/16=28 → 28x28=784 → 2x2 池化 → 14x14；1024 = vit_large embed_dim。\n"
            "  请确认 extract_ijepa.py 的 --crop-size 448 --pool 2。"
            % (len(bad_shape), bad_shape[:3]))

    # ---- 4) 特征帧数 T 是否覆盖源视频全长（start_idx 硬要求）----
    if t_values:
        t_min, t_max = min(t_values), max(t_values)
        print("[特征帧数] T 分布：min=%d  max=%d  n=%d" % (t_min, t_max, len(t_values)))
        if t_max <= 49:
            print("  疑似 176 旧 49 帧口径（ab_data/vjepa_feat 实测 T=35~49）。"
                  "训练侧现在按 start_idx 取条件帧，\n"
                  "     T 不足会在第一个 batch 抛 ValueError；"
                  "长视频需用 tools/extract_ijepa.py（默认 --max-frames 0 = 全片）重新提取。")

    if problems:
        print("=" * 70)
        print("[jepa 预检失败] %s" % args.meta)
        print("=" * 70)
        for k, p in enumerate(problems, 1):
            print("\n(%d) %s" % (k, p))
        print("")
        return 1

    print("[jepa 预检 OK] %s：%d 条样本，jepa_path / vjepa_path 齐备%s"
          % (args.meta, len(items),
             "，npy 形状正确" if (args.root and not args.no_file_check) else "（未查文件）"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
