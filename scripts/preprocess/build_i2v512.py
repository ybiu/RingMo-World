# -*- coding: utf-8 -*-
"""把源序列统一成 N 帧 / R×R 的 i2v clip，并同步重采样 I-JEPA 特征。

为什么需要
----------
`scripts/inference/run_prediction.py` 按 `<seq_id>.npy` 找 I-JEPA 特征，并按
`frame = 8 * group` 取帧（group 0..3 ⇒ 下标 0/8/16/24）。这隐含假设特征数组与
`{1..32}.jpg` 处在同一个 32 帧网格上。而 `tools/extract_ijepa.py` 产出的是
「整段源视频的逐帧特征」，两者网格不同 —— 必须由本脚本用同一个 `np.linspace`
同时重采样帧与特征，才能让下标一一对应。

原始协议
--------
评测协议要求每个序列目录里有 `1.jpg … 32.jpg`，按 8 帧一组划成 4 组：
第 i 组用 8i+1..8i+4 当条件帧、8i+5..8i+8 当真值。源视频的分辨率与帧数各不相同
（220×222 到 1280×720、35 到 569 帧），直接拿去评测会和训练口径不一致。
这里所有序列都按同一规则（沿时间均匀取帧 + resize 短边 + 中心裁剪）落成 clip，
训练和评测共用同一份像素。

参数
----
``--frames`` / ``--res`` 控制输出网格，目录后缀跟随 ``--res``（``<REGIME>_<res>``）。
``--paper`` 是 ``--frames 8 --res 256`` 的快捷方式。

输出
----
<OUT>/
    videos/<REGIME>_<res>/<seq_id>/{1..N}.jpg     clip 帧
    vjepa/<REGIME>_<res>/<seq_id>.npy             重采样后的特征 [N, 196, 1024]
    meta_train.json / meta_test.json              训练 / 测试清单
"""

import argparse
import json
import os
import random

import decord
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

N_FRAMES = 32          # 默认值；--frames 可覆盖
RES = 512              # 默认值；--res 可覆盖
TEST_PER_REGIME = 20
SEED = 42

# 论文预测协议（Experiment.tex L307）的口径，用 --frames 8 --res 256 启用：
#   「non-overlapping sliding windows of length 40 and uniformly sample 8 frames per window.
#    The first 4 frames serve as input and the next 4 as ground truth.
#    All frames are resized to 256×256.」
#   ⇒ 4 帧入 + 4 帧出，run_prediction.py --protocol paper 直接消费。
#   注意：论文的 4415/1250/2918 划分来自 ERA 滑窗切分，本脚本是「每条源序列取一个 clip」，
#   **不产生论文那个数量级**；要复现论文划分需另做 ERA 滑窗切分（见 docs/ 已知缺口）。
PAPER_FRAMES = 8
PAPER_RES = 256

IMG_MEAN_NOTE = "resize(min side)->512 + center crop 512"


def load_clip(path, n_frames=N_FRAMES):
    """沿时间均匀取 n_frames 帧，返回 uint8 [T,H,W,3] 与所选源帧下标。"""
    vr = decord.VideoReader(path, num_threads=2)
    total = len(vr)
    idx = np.linspace(0, total - 1, n_frames).round().astype(int)
    idx = np.clip(idx, 0, total - 1)
    frames = vr.get_batch(idx.tolist()).asnumpy()  # [T,H,W,3] uint8 RGB
    return frames, idx, total


def to_square(frames, res=RES):
    """与训练 transform 一致：短边缩到 res，再中心裁剪 res x res。

    输入是 `load_clip` 返回的 uint8 [T,H,W,3]；先转成 float [T,C,H,W] 才能喂给
    `F.interpolate`。这一行在 的首次移植中被漏掉，导致
    `UnboundLocalError: cannot access local variable 'x'`；
    实测 `load_clip -> to_square` 时暴露，已按原版补回。
    """
    x = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
    h, w = x.shape[-2:]
    scale = res / min(h, w)
    nh, nw = max(res, int(round(h * scale))), max(res, int(round(w * scale)))
    x = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False)
    top, left = (nh - res) // 2, (nw - res) // 2
    x = x[:, :, top:top + res, left:left + res]
    u8 = (x.clamp(0, 1).permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)
    return u8


def write_mp4(frames, path, fps=4):
    """cv2/ffmpeg 对非 ASCII 路径不稳，统一先写同盘临时名再 rename。"""
    import cv2
    tmp = path + ".tmp.mp4"  # 必须与目标同挂载点，/tmp 是另一个设备
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                         (frames.shape[2], frames.shape[1]))
    for f in frames:
        vw.write(f[:, :, ::-1])  # RGB -> BGR
    vw.release()
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True,
                    help="源数据根目录；"
                         "meta 里的 file_path / vjepa_path 相对它解析")
    ap.add_argument("--meta", required=True,
                    help="源清单 JSON，"
                         "每条含 file_path / text / regime / vjepa_path")
    ap.add_argument("--out", required=True, help="输出根目录")
    ap.add_argument("--frames", type=int, default=N_FRAMES,
                    help="每条序列均匀取多少帧。默认 %d（i2v512 口径）；"
                         "论文预测协议用 %d（4 帧入 + 4 帧出，Experiment.tex L307）"
                         % (N_FRAMES, PAPER_FRAMES))
    ap.add_argument("--res", type=int, default=RES,
                    help="输出边长（短边缩放 + 中心裁剪）。默认 %d（i2v512 口径）；"
                         "论文预测协议用 %d（Experiment.tex L307「resized to 256x256」）"
                         % (RES, PAPER_RES))
    ap.add_argument("--test-per-regime", type=int, default=TEST_PER_REGIME,
                    help="每个 regime 划到 test 的序列数，默认 %d" % TEST_PER_REGIME)
    ap.add_argument("--paper", action="store_true",
                    help="快捷方式：等价于 --frames %d --res %d（论文预测协议）。"
                         "论文的 4415/1250/2918 划分来自 ERA 滑窗切分，本脚本是"
                         "「每条源序列取一个 clip」，数量级不同 —— 见 docs/ 已知缺口。"
                         % (PAPER_FRAMES, PAPER_RES))
    args = ap.parse_args()

    n_frames = args.frames
    res = args.res
    if args.paper:
        n_frames, res = PAPER_FRAMES, PAPER_RES
    if n_frames < 8:
        raise SystemExit("--frames 至少为 8：run_prediction.py 的 paper 协议要 4 条件 + 4 真值")
    if res % 16 != 0:
        raise SystemExit("--res 必须是 16 的倍数（CogVideoX-Fun 的 latent 下采样要求）")

    # 目录后缀跟随 res：run_prediction.py 用 glob("*_512") 找 regime 目录，
    # 所以 256 口径必须落成 <REGIME>_256，否则扫描不到。
    suffix = "_%d" % res
    print("[cfg] frames=%d res=%d suffix=%s test_per_regime=%d"
          % (n_frames, res, suffix, args.test_per_regime), flush=True)

    ROOT, OUT = args.root, args.out
    meta = json.load(open(args.meta, encoding="utf-8"))
    by_regime = {}
    for e in meta:
        by_regime.setdefault(e["regime"], []).append(e)

    rng = random.Random(SEED)
    train, test, manifest = [], [], []
    n_approx = 0
    for regime, items in sorted(by_regime.items()):
        items = sorted(items, key=lambda x: x["file_path"])
        rng.shuffle(items)
        for k, e in enumerate(items):
            split = "test" if k < args.test_per_regime else "train"
            name = "%s_%03d" % (regime, k)
            src = os.path.join(ROOT, e["file_path"])

            frames, idx, total = load_clip(src, n_frames)
            frames = to_square(frames, res)

            clip_rel = "clips/%s.mp4" % name
            os.makedirs(os.path.join(OUT, "clips"), exist_ok=True)
            write_mp4(frames, os.path.join(OUT, clip_rel))

            # JEPA 特征按同样的时间点重采样，保证与 clip 帧一一对应
            vj_rel = None
            vj_src = e.get("vjepa_path") or e.get("jepa_path")
            if vj_src:
                p = os.path.join(ROOT, vj_src)
                if os.path.exists(p):
                    a = np.load(p)
                    if a.shape[0] == total:
                        a = a[idx]                       # 精确对齐
                    elif a.shape[0] != n_frames:
                        a = a[np.linspace(0, a.shape[0] - 1, n_frames).round().astype(int)]
                        n_approx += 1                    # 近似对齐（见模块 docstring）
                    os.makedirs(os.path.join(OUT, "vjepa"), exist_ok=True)
                    vj_rel = "vjepa/%s.npy" % name
                    np.save(os.path.join(OUT, vj_rel), a)

            item = {
                "file_path": clip_rel,
                "text": e["text"],
                "type": "video",
                "width": res,
                "height": res,
                "regime": regime,
                # 训练侧 dataset 读 jepa_path（回退 vjepa_path），两个键都写以兼容两侧
                "jepa_path": vj_rel,
                "vjepa_path": vj_rel,
                "source": src,
                "platform": e.get("platform"),
            }
            (test if split == "test" else train).append(item)

            if split == "test":
                d = os.path.join(OUT, "test", "%s%s" % (regime, suffix), name)
                os.makedirs(d, exist_ok=True)
                # 直接用 PIL 存 jpg：cv2 对非 ASCII 路径不稳
                for j in range(n_frames):
                    Image.fromarray(frames[j]).save(os.path.join(d, "%d.jpg" % (j + 1)),
                                                    quality=95)

            manifest.append({"name": name, "regime": regime, "split": split,
                             "src": src, "n_src_frames": int(total),
                             "sample_idx": idx.tolist()})
            print("[%s] %s  src_frames=%d" % (split, name, total), flush=True)

    json.dump(train, open(os.path.join(OUT, "meta_train.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    json.dump(test, open(os.path.join(OUT, "meta_test.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    json.dump(manifest, open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("train=%d test=%d" % (len(train), len(test)))
    if n_approx:
        print("[警告] %d 条序列的特征数组没有覆盖整段源视频，走了 linspace 近似重采样，"
              "特征与帧只是近似对齐（多组协议下 group 1/2/3 用的下标会有偏差）。"
              "要精确对齐请用覆盖全长的特征重新提取。" % n_approx)


if __name__ == "__main__":
    main()
