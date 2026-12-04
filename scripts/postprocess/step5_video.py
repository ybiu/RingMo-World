# -*- coding: utf-8 -*-
"""时空补全 / 第五步：12 个月度序列短片（1.2 s/月 + 0.45 s 余弦交叉）

输出 ``outputs/monthly_sequence_<year>.mp4``，左下角标注月份与来源（observed / generated）。
月份来源取自 ``configs/months_plan.json`` 的 ``anchors``，与 step4 保持一致。

环境变量：
  MONTHLY_OUT_ROOT  产品根目录（默认 <repo>/outputs）
  MONTHS_PLAN       计划文件路径（默认 configs/months_plan.json）
"""
import json
import math
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.environ.get("MONTHLY_OUT_ROOT", os.path.join(BASE, "outputs"))
IMGS = os.path.join(OUT, "monthly_optical")
PLAN_PATH = os.environ.get("MONTHS_PLAN",
                           os.path.join(BASE, "configs", "months_plan.json"))
W = H = 900
FPS = 30
HOLD, FADE = 36, 14

# 标注字体，按平台依次尝试；都不可用时退回 PIL 内置位图字体
FONT_CANDIDATES = (
    "C:/Windows/Fonts/msyhbd.ttc",                                 # Windows 微软雅黑粗
    "/System/Library/Fonts/PingFang.ttc",                          # macOS 苹方
    "/System/Library/Fonts/STHeiti Medium.ttc",                    # macOS 黑体
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",         # Linux Noto CJK
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",                # Linux 文泉驿
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)


def load_font(size):
    for path in FONT_CANDIDATES:
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def load_plan():
    with open(PLAN_PATH, encoding="utf-8") as f:
        return json.load(f)


def frame(i, year, real, f_mon, f_tag):
    im = Image.open(os.path.join(IMGS, "%d-%02d.png" % (year, i))).convert("RGB")
    im = im.resize((W, H), Image.LANCZOS)
    d = ImageDraw.Draw(im, "RGBA")
    d.rectangle([0, H - 96, W, H], fill=(0, 0, 0, 120))
    d.text((26, H - 78), "%d-%02d" % (year, i), font=f_mon, fill=(255, 255, 255))
    d.text((170, H - 72), "observed" if i in real else "generated", font=f_tag,
           fill=(140, 225, 160) if i in real else (140, 190, 255))
    return im


def ease(t):
    return 0.5 - 0.5 * math.cos(math.pi * max(0.0, min(1.0, t)))


def main():
    plan = load_plan()
    year = plan.get("year", 2024)
    real = {int(k) for k in plan["anchors"]}
    f_mon, f_tag = load_font(30), load_font(20)

    video = os.path.join(OUT, "monthly_sequence_%d.mp4" % year)
    vw = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    if not vw.isOpened():
        raise SystemExit("无法创建视频写入器：%s" % video)

    fr = [frame(i, year, real, f_mon, f_tag) for i in range(1, 13)]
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
