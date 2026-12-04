# -*- coding: utf-8 -*-
"""Step 3: radiometric harmonisation across dates.

Applies a per-date linear contrast stretch so that all frames share the same
P1–P99 spread.  Only the contrast is adjusted; hue and colour balance are
unchanged so that seasonal or land-cover differences are preserved rather than
erased.

Output:
  work/<date>_<2×WORK_SIZE>h.png   harmonised image for each date

Configuration via environment variables:
  WORK_SIZE      working resolution used in step1 (default: 1024; output is
                 written at 2× this, e.g. 2048 by default)
  TARGET_SPAN    target P1–P99 contrast span in [0,255] (default: 190)
  STRETCH_FRAC   fraction of the computed scale applied (default: 0.85;
                 values < 1 avoid over-stretching)
"""
import glob
import os
import re
import sys

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
WORK = os.path.join(BASE, "work")
WORK_SIZE = int(os.environ.get("WORK_SIZE", "1024"))
OUT_SIZE = WORK_SIZE * 2
TARGET_SPAN = float(os.environ.get("TARGET_SPAN", "190"))
STRETCH_FRAC = float(os.environ.get("STRETCH_FRAC", "0.85"))


def discover_dates():
    pattern = os.path.join(WORK, "*_%d.png" % WORK_SIZE)
    files = sorted(glob.glob(pattern))
    if not files:
        sys.exit(
            "No *_%d.png files found in %s.\n"
            "Run step1_downsample.py first." % (WORK_SIZE, WORK)
        )
    dates = []
    for f in files:
        m = re.search(r"(\d{8})_", os.path.basename(f))
        if m:
            dates.append(m.group(1))
    return dates


def main():
    dates = discover_dates()
    src_env = os.environ.get("OPTICAL_TIF_DIR", os.path.join(BASE, "raw_tif"))

    print("date        span_in  span_out  scale  mean_in  mean_out  std_in  std_out")
    for d in dates:
        # 源图优先级（**顺序很重要**）：
        #   1) 原始 TIFF —— 质量最好；
        #   2) step1 已产出的真 <2×WORK_SIZE> 降采样 `work/<date>_<OUT_SIZE>.png`；
        #   3) 只有它也没有时，才把 `work/<date>_<WORK_SIZE>.png` 放大（会损失细节）。
        #
        # 之前这里直接跳到第 3 步，导致 `*_2048h.png` 实际是 1024 放大来的
        #    （实测 PSNR(2048h, harmonize(放大 1024)) = 47~48 dB，而 vs harmonize(真 2048) 只有 28~29 dB），
        #    而 step4_assemble.py 的真实月份与 ENDS 读的就是 `*_2048h.png`。
        tif_candidates = glob.glob(os.path.join(src_env, "*%s*.tif" % d))
        native_2x = os.path.join(WORK, "%s_%d.png" % (d, OUT_SIZE))
        base_1x = os.path.join(WORK, "%s_%d.png" % (d, WORK_SIZE))
        if tif_candidates:
            src_path = tif_candidates[0]
            src_note = "原始 TIFF"
        elif os.path.isfile(native_2x):
            src_path = native_2x
            src_note = "step1 的 %d² 降采样" % OUT_SIZE
        else:
            src_path = base_1x
            src_note = "由 %d² 放大（细节有损；step1 未产出 %d²）" % (WORK_SIZE, OUT_SIZE)

        im = Image.open(src_path).convert("RGB")
        if im.size != (OUT_SIZE, OUT_SIZE):
            im = im.resize((OUT_SIZE, OUT_SIZE), Image.LANCZOS)
        a = np.asarray(im, dtype=np.float32)
        g = a.mean(2)
        p1, p99 = np.percentile(g, 1), np.percentile(g, 99)
        span = max(1.0, p99 - p1)
        scale = 1.0 + (TARGET_SPAN / span - 1.0) * STRETCH_FRAC
        med = float(np.median(g))
        b = np.clip((a - med) * scale + med, 0, 255)
        out_path = os.path.join(WORK, "%s_%dh.png" % (d, OUT_SIZE))
        Image.fromarray(b.astype(np.uint8)).save(out_path, optimize=True)

        ga = b.mean(2)
        print("%s  %6.1f   %6.1f    %.3f  %7.1f  %8.1f  %6.1f  %7.1f  [%s]"
              % (d, span, np.percentile(ga, 99) - np.percentile(ga, 1),
                 scale, g.mean(), ga.mean(), g.std(), ga.std(), src_note))
    print("done: harmonised images written to %s" % WORK)


if __name__ == "__main__":
    main()
