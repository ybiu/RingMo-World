# -*- coding: utf-8 -*-
"""时空补全 / 第六步：无标注原片

与 step5_video.py 同一时序（1.2 s/月 + 0.45 s 余弦交叉），但不叠任何文字、色条、角标，
纯影像序列，分辨率取 ``WORK_SIZE``（默认 1024），方便直接拿去剪辑。

输出 ``outputs/monthly_sequence_<year>_raw.mp4``

环境变量：
  MONTHLY_OUT_ROOT  产品根目录（默认 <repo>/outputs）
  MONTHS_PLAN       计划文件路径（默认 configs/months_plan.json）
  WORK_SIZE         原始分辨率（默认 1024）
"""
import json
import math
import os

import cv2
import numpy as np
from PIL import Image

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.environ.get("MONTHLY_OUT_ROOT", os.path.join(BASE, "outputs"))
IMGS = os.path.join(OUT, "monthly_optical")
PLAN_PATH = os.environ.get("MONTHS_PLAN",
                           os.path.join(BASE, "configs", "months_plan.json"))
W = H = int(os.environ.get("WORK_SIZE", "1024"))
FPS = 30
HOLD, FADE = 36, 14


def ease(t):
    return 0.5 - 0.5 * math.cos(math.pi * max(0.0, min(1.0, t)))


def main():
    with open(PLAN_PATH, encoding="utf-8") as f:
        year = json.load(f).get("year", 2024)

    fr = [Image.open(os.path.join(IMGS, "%d-%02d.png" % (year, i)))
          .convert("RGB").resize((W, H), Image.LANCZOS) for i in range(1, 13)]

    video = os.path.join(OUT, "monthly_sequence_%d_raw.mp4" % year)
    vw = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    if not vw.isOpened():
        raise SystemExit("无法创建视频写入器：%s" % video)

    n = 0
    for i in range(12):
        for _ in range(HOLD):
            vw.write(cv2.cvtColor(np.asarray(fr[i]), cv2.COLOR_RGB2BGR))
            n += 1
        if i < 11:
            for k in range(FADE):
                bl = Image.blend(fr[i], fr[i + 1], ease((k + 1) / (FADE + 1)))
                vw.write(cv2.cvtColor(np.asarray(bl), cv2.COLOR_RGB2BGR))
                n += 1
    vw.release()
    print("written %s  %d frames  %.1f s  %d KB"
          % (video, n, n / FPS, os.path.getsize(video) // 1024))


if __name__ == "__main__":
    main()
