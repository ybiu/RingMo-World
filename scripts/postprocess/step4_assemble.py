# -*- coding: utf-8 -*-
"""时空补全 / 第四步：组装月度影像产品。

月份来源由 ``configs/months_plan.json`` 唯一决定：
  - ``anchors`` 里的月份用真实锚点影像（``work/<date>_<2*WORK_SIZE>h.png``）；
  - ``segments`` 里的月份用 ``gen/<段名>_<帧号>.png``（由 ``select_frames.py`` 挑出）。

生成帧做两件事：
  1) 时间线性色调匹配：把均值/标准差按 t 在两端真实锚点之间插值，消除接缝处的色跳；
  2) 轻度 USM（radius 1.0 / 40%），把扩散模型的糊感往真实影像的锐度拉一点。

环境变量：
  WORK_SIZE          工作分辨率（默认 1024）；读取 ``work/<date>_<2*WORK_SIZE>h.png``
  MONTHS_PLAN        计划文件路径（默认 configs/months_plan.json）
  GEN_DIR            挑帧目录（默认 <repo>/gen）
  MONTHLY_OUT_DIR    产品输出目录（默认 <repo>/outputs/monthly_optical）
"""
import json
import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
WORK = os.path.join(BASE, "work")
GEN = os.environ.get("GEN_DIR", os.path.join(BASE, "gen"))
OUT = os.environ.get("MONTHLY_OUT_DIR", os.path.join(BASE, "outputs", "monthly_optical"))
PLAN_PATH = os.environ.get("MONTHS_PLAN",
                           os.path.join(BASE, "configs", "months_plan.json"))

WORK_SIZE = int(os.environ.get("WORK_SIZE", "1024"))
HARMONIZED_SIZE = WORK_SIZE * 2          # step3 写出的协调化影像边长
N = WORK_SIZE                            # 月度产品的输出边长

# 拼图标注字体，按平台依次尝试；都不可用时退回 PIL 内置位图字体
FONT_CANDIDATES = (
    "C:/Windows/Fonts/msyh.ttc",                                  # Windows 微软雅黑
    "/System/Library/Fonts/PingFang.ttc",                         # macOS 苹方
    "/System/Library/Fonts/STHeiti Light.ttc",                    # macOS 黑体
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",     # Linux Noto CJK
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",               # Linux 文泉驿
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


def load_plan(path=PLAN_PATH):
    """读入月度计划；缺 ``anchors`` / ``segments`` 时报错。"""
    with open(path, encoding="utf-8") as f:
        plan = json.load(f)
    for key in ("anchors", "segments"):
        if key not in plan:
            raise SystemExit("计划文件缺少字段 %r：%s" % (key, path))
    return plan


def harmonized(date):
    """某日期的协调化影像路径（边长 ``2 * WORK_SIZE``）。"""
    return os.path.join(WORK, "%s_%dh.png" % (date, HARMONIZED_SIZE))


def frame_index(m, m0, m1, n):
    """月份 m 在 [m0, m1] 段内的帧号（四舍五入，half-up）。与 select_frames.py 同式。"""
    return int(math.floor((m - m0) / float(m1 - m0) * (n - 1) + 0.5))


def build_plan(plan):
    """由计划文件构建 ``(PLAN, ENDS)``。

    PLAN 每项为 ``(月份, 路径, 是否真实, 段落标识, t)``，按月份升序；
    ENDS 为 ``{段名: (起锚点路径, 止锚点路径)}``，供色调匹配插值。
    """
    entries = {}
    for mon_str, date in plan["anchors"].items():
        entries[int(mon_str)] = (harmonized(date), True, None, None)

    ends = {}
    for seg in plan["segments"]:
        name, m0, m1, n = seg["name"], seg["m0"], seg["m1"], seg["n"]
        ends[name] = (harmonized(plan["anchors"][str(m0)]),
                      harmonized(plan["anchors"][str(m1)]))
        for mon in seg["months"]:
            idx = frame_index(mon, m0, m1, n)
            t = (mon - m0) / float(m1 - m0)
            entries[int(mon)] = (os.path.join(GEN, "%s_%02d.png" % (name, idx)),
                                 False, name, t)

    plan_rows = [(mon,) + entries[mon] for mon in sorted(entries)]
    return plan_rows, ends


def load(path):
    return np.asarray(Image.open(path).convert("RGB").resize((N, N), Image.LANCZOS),
                      np.float32)


def stats(a):
    return [(a[..., c].mean(), a[..., c].std() + 1e-6) for c in range(3)]


_COLOR_CACHE = {}


def color_match(a, seg, t, ends):
    """把 a 的每通道均值/方差映射到 seg 两端锚点按 t 插值的目标上。"""
    if seg not in _COLOR_CACHE:
        pa, pb = ends[seg]
        _COLOR_CACHE[seg] = (stats(load(pa)), stats(load(pb)))
    sa, sb = _COLOR_CACHE[seg]
    out = np.empty_like(a)
    for c in range(3):
        m0 = sa[c][0] * (1 - t) + sb[c][0] * t
        s0 = sa[c][1] * (1 - t) + sb[c][1] * t
        cur_m, cur_s = a[..., c].mean(), a[..., c].std() + 1e-6
        out[..., c] = (a[..., c] - cur_m) * (s0 / cur_s) * 0.85 + m0
    return np.clip(out, 0, 255)


def sharpen(im, radius=1.0, pct=40):
    return im.filter(ImageFilter.UnsharpMask(radius=radius, percent=pct, threshold=2))


def load_font(size=22):
    for path in FONT_CANDIDATES:
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def main():
    plan = load_plan()
    plan_rows, ends = build_plan(plan)
    year = plan.get("year", 2024)

    os.makedirs(OUT, exist_ok=True)
    made = []
    for mon, path, real, seg, t in plan_rows:
        a = load(path)
        im = Image.fromarray(a.astype(np.uint8))
        if not real:
            a = color_match(a, seg, t, ends)
            im = sharpen(Image.fromarray(a.astype(np.uint8)))
        f = os.path.join(OUT, "%d-%02d.png" % (year, mon))
        im.save(f)
        made.append((mon, im, real))
        print("%d-%02d  %-9s  %s  mean %.1f"
              % (year, mon, "real" if real else "generated", f, a.mean()))

    # 4×3 拼图
    cols, rows = 4, 3
    s = 512
    sheet = Image.new("RGB", (s * cols, s * rows + 30), (14, 14, 16))
    d = ImageDraw.Draw(sheet)
    font = load_font(22)
    for k, (mon, im, real) in enumerate(made):
        x, y = (k % cols) * s, (k // cols) * s + 30
        sheet.paste(im.resize((s, s), Image.LANCZOS), (x, y))
        d.rectangle([x, y, x + s - 1, y + s - 1], outline=(45, 46, 52))
        d.text((x + 8, y + 6), "%d-%02d" % (year, mon), font=font, fill=(255, 255, 255))
        d.text((x + 8, y + 32), "observed" if real else "generated", font=font,
               fill=(120, 210, 140) if real else (120, 175, 255))
    sheet_path = os.path.join(OUT, "..", "monthly_sheet_%d_4x3.png" % year)
    sheet.save(sheet_path)
    print("sheet -> %s" % os.path.abspath(sheet_path))


if __name__ == "__main__":
    main()
