# -*- coding: utf-8 -*-
r"""motion index 路由：为每个序列选出 SOSB / DOSB / DODB 专家。

定义
----
相邻帧的稠密 Farneback 光流（4 层金字塔、21×21 窗口、5 次迭代、多项式邻域 5、σ=1.2），
取幅值 ``|F|`` 在目标区域内外的均值，各除以 10 px 参考位移并 clip 到 [0,1]：

    mi_target = clip(mean|F| in  region / 10, 0, 1)
    mi_bg     = clip(mean|F| out region / 10, 0, 1)

阈值 τ = 0.7。序列级 index 由相邻帧两两算光流后取平均得到。

掩码来源（两种输入方式）
------------------------
``derive``（默认，``route_code_from_video``）
    由光流幅值阈值分割派生：``thr = max(0.8, median + 3·MAD)``，二值化后做 5×5 椭圆核
    闭运算 + 2 次膨胀，丢弃面积 < 0.5% 画面的连通域；掩码总占比 < 0.2% 时视为「无区域」。
    无区域时 ``mi_target`` 取整帧均值 / 10、``mi_bg`` ≡ 0。
    光流在长边 512 的尺度上计算，序列均匀抽 16 帧。
``external``（``route_frames`` / ``route_sequence_dir`` + ``load_roi_mask``）
    使用调用方提供的 ROI 掩码（``<seq_id>.{png,jpg,npy}``，灰度 >127 视为目标），
    形状不符时用 ``INTER_NEAREST`` 对齐到首帧尺寸。掩码缺失时抛错，不按整幅画面算。

路由规则（两种）
----------------
``route_code_style``（默认）—— 链式，``mi_target`` 先判::

    mi_target < tau            ->  SOSB
    mi_target >= tau, mi_bg < tau  ->  DOSB
    其余                        ->  DODB

``route_from_indices`` —— 四组合，逐项比较::

    mi_target <  tau 且 mi_bg <  tau ->  SOSB  (目标静止 + 背景静止)
    mi_target >= tau 且 mi_bg <  tau ->  DOSB  (目标运动 + 背景静止)
    mi_target >= tau 且 mi_bg >= tau ->  DODB  (目标运动 + 背景运动)
    mi_target <  tau 且 mi_bg >= tau ->  None  (目标静止 + 背景位移)

最后一种组合需要跟踪相机（目标不动而背景整体位移），返回 ``None`` 交由调用方处置。

关于 ``static``
---------------
``static`` 指相机与场景之间无相对位移（光流所度量者），不是「视觉不变」。
季节变化、土地覆盖转换、城市扩张只改内容不产生位移，motion index 仍然接近 0。

自检
----
    python scripts/inference/motion_router.py

会在真实锚点影像上做已知位移的数值标定，并打印两种规则的判定边界。
"""

from __future__ import annotations

import os
from typing import Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "TAU",
    "REF_PX",
    "REGIME_NAMES",
    "CODE_N_FRAMES",
    "CODE_MAX_SIDE",
    "farneback_flow",
    "flow_magnitude",
    "motion_index",
    "regime_indices",
    "route_from_indices",
    "route_code_style",
    "route_frames",
    "route_sequence_dir",
    "load_roi_mask",
    "read_frames_uniform",
    "shrink_to",
    "motion_map",
    "derive_mask",
    "route_code_from_video",
]

# --------------------------------------------------------------------------- #
# motion index 常量
# --------------------------------------------------------------------------- #
TAU = 0.7          # 路由阈值
REF_PX = 10.0      # 参考位移（像素）

# Farneback 参数
FARNEBACK_LEVELS = 4        # "four pyramid levels"
FARNEBACK_WINSIZE = 21      # "$21\times21$ window"
FARNEBACK_ITERATIONS = 5    # "five iterations"
FARNEBACK_POLY_N = 5        # "polynomial neighbourhood size 5"
FARNEBACK_POLY_SIGMA = 1.2  # "$\sigma=1.2$"
FARNEBACK_PYR_SCALE = 0.5   # 金字塔缩放比

# --------------------------------------------------------------------------- #
# 派生掩码与抽帧常量
# --------------------------------------------------------------------------- #
CODE_N_FRAMES = 16      # 序列均匀抽帧数
CODE_MAX_SIDE = 512     # _shrink(max_side=512)：光流在 512 尺度上算
MASK_MIN_THR = 0.8      # derive_mask: thr = max(0.8, med + 3*MAD)，低于 0.8 px 视为静止
MASK_MAD_K = 3.0        # derive_mask: med + 3.0 * MAD
MASK_MIN_CC_AREA = 0.005  # derive_mask: 连通域面积 >= 0.5% 画面才保留
MASK_MIN_TOTAL = 0.002    # derive_mask: 掩码总占比 < 0.2% 视为「无区域」
MASK_MORPH_K = 5          # derive_mask: 5x5 椭圆核
MASK_DILATE_ITERS = 2     # derive_mask: 闭运算后膨胀 2 次

REGIME_NAMES = ("SOSB", "DOSB", "DODB")
REGIME2IDX = {name: i for i, name in enumerate(REGIME_NAMES)}


# --------------------------------------------------------------------------- #
# 光流
# --------------------------------------------------------------------------- #
def _to_uint8_gray(image: np.ndarray) -> np.ndarray:
    """转成 OpenCV Farneback 需要的 uint8 单通道。"""
    a = np.asarray(image)
    if a.ndim == 3:
        if a.shape[-1] >= 3:
            a = a[..., :3] @ np.array([0.299, 0.587, 0.114], dtype=np.float64)
        else:
            a = a[..., 0]
    a = a.astype(np.float64)
    lo, hi = float(a.min()), float(a.max())
    if hi - lo < 1e-8:
        return np.zeros(a.shape, dtype=np.uint8)
    if lo >= 0.0 and hi <= 1.0:      # [0,1] 浮点图
        a = a * 255.0
    return np.clip(a, 0, 255).astype(np.uint8)


def farneback_flow(prev: np.ndarray, curr: np.ndarray) -> np.ndarray:
    """相邻两帧的稠密 Farneback 光流，形状 ``(H, W, 2)``，分量 ``(dx, dy)``。

    参数严格按 ``Method.tex`` L174。OpenCV 约定为 ``dst(p) ≈ src(p + F(p))``。
    """
    import cv2  # 局部 import：无 OpenCV 时本模块仍可 import，只是不能算光流

    p = _to_uint8_gray(prev)
    c = _to_uint8_gray(curr)
    if p.shape != c.shape:
        raise ValueError("帧尺寸不一致：%s vs %s" % (p.shape, c.shape))
    flow = cv2.calcOpticalFlowFarneback(
        p, c, None,
        pyr_scale=FARNEBACK_PYR_SCALE,
        levels=FARNEBACK_LEVELS,
        winsize=FARNEBACK_WINSIZE,
        iterations=FARNEBACK_ITERATIONS,
        poly_n=FARNEBACK_POLY_N,
        poly_sigma=FARNEBACK_POLY_SIGMA,
        flags=0,
    )
    return flow.astype(np.float64)


def flow_magnitude(flow: np.ndarray) -> np.ndarray:
    """逐像素位移幅值 ``|F_t|``，形状 ``(H, W)``。"""
    f = np.asarray(flow, dtype=np.float64)
    if f.ndim != 3 or f.shape[-1] != 2:
        raise ValueError("flow 形状应为 (H, W, 2)，实际 %s" % (f.shape,))
    return np.sqrt(f[..., 0] ** 2 + f[..., 1] ** 2)


# --------------------------------------------------------------------------- #
# motion index
# --------------------------------------------------------------------------- #
def motion_index(mag: np.ndarray,
                 region_mask: Optional[np.ndarray] = None,
                 ref_px: float = REF_PX,
                 clip: bool = True) -> float:
    """区域内平均 ``|F|`` 除以 ``ref_px``。

    ``region_mask=None`` 表示整幅画面。掩码全 0 时返回 0.0（区域为空，无位移可言）。
    """
    if ref_px <= 0:
        raise ValueError("ref_px 必须为正")
    mag = np.asarray(mag, dtype=np.float64)
    if region_mask is None:
        mean_mag = float(mag.mean()) if mag.size else 0.0
    else:
        w = np.asarray(region_mask, dtype=np.float64)
        if w.shape != mag.shape:
            raise ValueError("掩码形状 %s 与光流幅值形状 %s 不一致" % (w.shape, mag.shape))
        denom = float(w.sum())
        if denom < 1e-8:
            return 0.0
        mean_mag = float((mag * w).sum() / denom)
    value = mean_mag / float(ref_px)
    return float(np.clip(value, 0.0, 1.0)) if clip else float(value)


def regime_indices(flow: np.ndarray,
                   target_mask: Optional[np.ndarray] = None,
                   ref_px: float = REF_PX) -> Tuple[float, float]:
    """返回 ``(mi_target, mi_bg)``：掩码内 / 掩码外的 motion index。

    ``target_mask=None`` 时视作全画面都是目标 ⇒ ``mi_bg = 0``。
    """
    mag = flow_magnitude(flow)
    if target_mask is None:
        return motion_index(mag, None, ref_px), 0.0
    m = np.asarray(target_mask, dtype=np.float64)
    return (motion_index(mag, m, ref_px),
            motion_index(mag, 1.0 - m, ref_px))


def route_from_indices(mi_target: float, mi_bg: float, tau: float = TAU) -> Optional[str]:
    """四组合路由：两个 index 各自与阈值比较，选出专家。

    返回 ``None`` 表示「目标静止 + 背景位移」这一未实例化组合，调用方必须显式处置。
    """
    t_static = mi_target < tau
    b_static = mi_bg < tau
    if t_static and b_static:
        return "SOSB"
    if (not t_static) and b_static:
        return "DOSB"
    if (not t_static) and (not b_static):
        return "DODB"
    return None  # 目标静止 + 背景位移：需要跟踪相机，交调用方处置


def route_code_style(mi_target: float, mi_bg: float, tau: float = TAU) -> str:
    """链式路由（默认）：``mi_target`` 先判，``mi_target < tau`` 时不看 ``mi_bg``。

    ::

        regime = "SOSB" if mi_t < TAU else ("DOSB" if mi_b < TAU else "DODB")

    与 ``route_from_indices`` 的差别：``mi_t < τ`` 时直接判 SOSB，不看 ``mi_b``，
    因此「目标静止 + 背景位移」落到 SOSB 而非 ``None``。
    """
    if mi_target < tau:
        return "SOSB"
    if mi_bg < tau:
        return "DOSB"
    return "DODB"



# --------------------------------------------------------------------------- #
# 序列级路由
# --------------------------------------------------------------------------- #
def route_frames(frames: Sequence[np.ndarray],
                 target_mask: Optional[np.ndarray] = None,
                 tau: float = TAU,
                 ref_px: float = REF_PX) -> Tuple[Optional[str], float, float]:
    """对一段输入帧算光流并路由。

    相邻帧两两算光流，取平均得到该序列的 index。

    返回 ``(regime, mi_target, mi_bg)``；``regime`` 可能为 ``None``（未实例化组合）。
    """
    if len(frames) < 2:
        raise ValueError("至少需要 2 帧才能算光流，实际 %d 帧" % len(frames))
    ts, bs = [], []
    for a, b in zip(frames[:-1], frames[1:]):
        flow = farneback_flow(a, b)
        mi_t, mi_b = regime_indices(flow, target_mask, ref_px=ref_px)
        ts.append(mi_t)
        bs.append(mi_b)
    mi_target = float(np.mean(ts))
    mi_bg = float(np.mean(bs))
    return route_from_indices(mi_target, mi_bg, tau=tau), mi_target, mi_bg


def load_roi_mask(path: str, shape: Tuple[int, int]) -> np.ndarray:
    """读入 ROI 掩码并对齐到 ``shape``（``(H, W)``），返回 float64 的 0/1 数组。

    路由只在给定区域上算；掩码缺失时抛错。
    掩码文件可以是灰度图（>127 视为目标）或 ``.npy``。
    """
    if not os.path.isfile(path):
        raise FileNotFoundError("ROI 掩码不存在：%s" % path)
    if path.lower().endswith(".npy"):
        m = np.load(path)
    else:
        import cv2
        m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise ValueError("无法读取 ROI 掩码：%s" % path)
    m = np.asarray(m)
    if m.ndim == 3:
        m = m[..., 0]
    if m.shape != tuple(shape):
        import cv2
        m = cv2.resize(m.astype(np.uint8), (shape[1], shape[0]),
                       interpolation=cv2.INTER_NEAREST)
    return (m > 127).astype(np.float64)


def route_sequence_dir(seq_dir: str,
                       frame_indices: Sequence[int],
                       roi_mask: Optional[np.ndarray] = None,
                       tau: float = TAU,
                       ref_px: float = REF_PX) -> Tuple[Optional[str], float, float]:
    """对 ``<seq_dir>/{i}.jpg`` 这类目录做路由（``frame_indices`` 为条件帧下标）。

    ``roi_mask`` 为 ``None`` 时按整幅画面算（此时 ``mi_bg`` 恒为 0 ⇒ 只会得到 SOSB/DOSB）。
    """
    import cv2

    frames = []
    for i in frame_indices:
        for ext in (".jpg", ".png", ".jpeg"):
            p = os.path.join(seq_dir, "%d%s" % (i, ext))
            if os.path.isfile(p):
                img = cv2.imread(p)
                if img is None:
                    raise ValueError("无法读取帧：%s" % p)
                frames.append(img)
                break
        else:
            raise FileNotFoundError("缺少帧 %d（试过 .jpg/.png/.jpeg）：%s" % (i, seq_dir))
    return route_frames(frames, roi_mask, tau=tau, ref_px=ref_px)


# --------------------------------------------------------------------------- #
# 派生掩码 + 链式路由（默认路径）
# --------------------------------------------------------------------------- #
def read_frames_uniform(path: str, n: int = CODE_N_FRAMES):
    """均匀抽 ``n`` 帧。**按帧号 seek**，不顺序解码全片（长视频快一个量级）。

    返回 BGR 帧列表；
    打不开或读不到帧时返回空列表（调用方按「无光流 → SOSB」处理）。
    """
    import cv2

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    if total > n:
        for i in np.linspace(0, total - 1, n).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, f = cap.read()
            if ok:
                frames.append(f)
    else:
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
    cap.release()
    return frames


def shrink_to(img: np.ndarray, max_side: int = CODE_MAX_SIDE) -> np.ndarray:
    """把帧缩到长边 ``max_side``。光流在 512 尺度上算 —— 与训练时一致，也快数倍。

    位移像素数随尺度等比缩小，而 ``ref_px`` 固定 10 px，因此这一步直接决定
    index 的数值与路由结果，不可省略。
    """
    import cv2

    h, w = img.shape[:2]
    s = max(h, w)
    if s <= max_side:
        return img
    r = max_side / float(s)
    return cv2.resize(img, (int(round(w * r)), int(round(h * r))),
                      interpolation=cv2.INTER_AREA)


def motion_map(frames: Sequence[np.ndarray], max_side: int = CODE_MAX_SIDE):
    """相邻帧 Farneback 幅值的**平均**，返回 ``(H, W)``；帧数 < 2 时返回 ``None``。

    先缩放再转灰度再算光流。
    """
    import cv2

    mags = []
    for a, b in zip(frames[:-1], frames[1:]):
        ga = cv2.cvtColor(shrink_to(a, max_side), cv2.COLOR_BGR2GRAY)
        gb = cv2.cvtColor(shrink_to(b, max_side), cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(
            ga, gb, None,
            FARNEBACK_PYR_SCALE, FARNEBACK_LEVELS, FARNEBACK_WINSIZE,
            FARNEBACK_ITERATIONS, FARNEBACK_POLY_N, FARNEBACK_POLY_SIGMA, 0)
        mags.append(np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2))
    return np.mean(mags, axis=0) if mags else None


def derive_mask(mag: np.ndarray) -> Tuple[np.ndarray, float]:
    """由光流幅值**派生**掩码：绝对阈值 + 形态学清理。返回 ``(mask, thr)``。

    步骤：

    1. ``thr = max(0.8, median + 3·MAD)`` —— 低于 0.8 px 一律视为静止；
    2. ``mag > thr`` 二值化；全 0 则返回空掩码；
    3. 5×5 椭圆核闭运算 + 膨胀 2 次；
    4. 去掉面积 < 0.5% 画面的连通域；
    5. 总占比 < 0.2% 视为「无区域」，返回空掩码。

    掩码完全由光流幅值分割得到，不依赖外部标注。
    """
    import cv2

    med = float(np.median(mag))
    mad = float(np.median(np.abs(mag - med))) + 1e-6
    thr = max(MASK_MIN_THR, med + MASK_MAD_K * mad)

    m = (mag > thr).astype(np.uint8)
    if m.sum() == 0:
        return np.zeros_like(m), thr

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                  (MASK_MORPH_K, MASK_MORPH_K))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    m = cv2.dilate(m, k, iterations=MASK_DILATE_ITERS)

    n_lab, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    h, w = m.shape
    keep = np.zeros_like(m)
    for i in range(1, n_lab):
        if stats[i, cv2.CC_STAT_AREA] >= MASK_MIN_CC_AREA * h * w:
            keep[lab == i] = 1
    m = keep

    if m.sum() < MASK_MIN_TOTAL * h * w:      # 太小 → 当作无区域
        return np.zeros_like(m), thr
    return m, thr


def route_code_from_video(path: str,
                          n_frames: int = CODE_N_FRAMES,
                          max_side: int = CODE_MAX_SIDE,
                          tau: float = TAU,
                          ref_px: float = REF_PX,
                          mask_out: Optional[str] = None):
    """端到端：视频 → ``(regime, mi_target, mi_bg, mask_area_ratio, thr)``。

    流程：
    - 帧数 < 2 ⇒ 直接 ``("SOSB", 0.0, 0.0)``；
    - 掩码为空 ⇒ ``mi_target`` = 整帧均值/10、``mi_bg`` = 0；
    - 掩码非空 ⇒ 掩码内/外分别求均值；
    - 路由走链式 ``route_code_style``。

    ``mask_out`` 给定时把掩码写成 8-bit PNG。
    """
    import cv2

    frames = read_frames_uniform(path, n_frames)
    mag = motion_map(frames, max_side) if len(frames) > 1 else None
    if mag is None:
        return "SOSB", 0.0, 0.0, 0.0, None

    m, thr = derive_mask(mag)
    h, w = m.shape
    if m.sum() == 0:
        mi_t = min(float(mag.mean()) / ref_px, 1.0)
        mi_b = 0.0
    else:
        inside = m.astype(bool)
        mi_t = min(float(mag[inside].mean()) / ref_px, 1.0)
        mi_b = min(float(mag[~inside].mean()) / ref_px, 1.0)

    if mask_out and m.sum() > 0:
        os.makedirs(os.path.dirname(os.path.abspath(mask_out)), exist_ok=True)
        cv2.imwrite(mask_out, m * 255)

    regime = route_code_style(mi_t, mi_b, tau=tau)
    return (regime, round(mi_t, 4), round(mi_b, 4), round(float(m.mean()), 4), thr)



# --------------------------------------------------------------------------- #
# 自检：python scripts/inference/motion_router.py
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    print("tau=%.1f  ref_px=%.1f" % (TAU, REF_PX))
    print("Farneback: levels=%d winsize=%d iters=%d poly_n=%d sigma=%.1f"
          % (FARNEBACK_LEVELS, FARNEBACK_WINSIZE, FARNEBACK_ITERATIONS,
             FARNEBACK_POLY_N, FARNEBACK_POLY_SIGMA))

    # ---- 1) 数值标定：把一幅影像平移已知像素，检查 index == shift / ref_px ----
    # 标定必须有可跟踪的结构：Farneback 在逐像素独立噪声上会严重低估位移，
    # 所以优先用 work/ 下的真实影像，没有时用带边缘的合成纹理。
    here = os.path.dirname(os.path.abspath(__file__))
    work = os.path.join(here, "..", "..", "work")
    cands = sorted(f for f in os.listdir(work) if f.endswith("_1024.png")) \
        if os.path.isdir(work) else []
    try:
        import cv2
    except ImportError:
        print("\n[1] 跳过数值标定：未安装 opencv-python")
        cv2 = None

    if cv2 is not None:
        if cands:
            img = cv2.resize(cv2.imread(os.path.join(work, cands[0])), (256, 256))
            label = "真实影像 %s" % cands[0]
        else:
            # 棋盘格 + 轻度模糊：给 Farneback 足够的可跟踪边缘。
            # 纯随机噪声不行 —— 逐像素独立噪声上没有可跟踪的结构，光流会退化为 0。
            yy, xx = np.mgrid[0:256, 0:256]
            base = ((((xx // 16) + (yy // 16)) % 2) * 120 + 60).astype(np.uint8)
            base = cv2.GaussianBlur(base, (0, 0), 1.5)
            img = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
            label = "合成棋盘格（work/ 下无真实影像）"
        H, W = img.shape[:2]
        print("\n[1] 数值标定（%s，整幅平移，裁掉 roll 边界）" % label)
        for sh in [0, 2, 4, 7, 10]:
            flow = farneback_flow(img, np.roll(img, sh, axis=1))
            core = flow_magnitude(flow)[:, 20:W - 20]      # 排除 roll 边界伪影
            mi = motion_index(core, None)
            print("    平移 %2d px -> mean|F|=%5.2f px  mi=%.3f  期望=%.2f"
                  % (sh, float(core.mean()), mi, sh / REF_PX))
        print("    （>10 px 时 mi 被 clip 到 1.0）")

    # ---- 2) 派生掩码：能否定位到高运动区 ----
    print("\n[2] derive_mask（合成运动场：128² 画幅，中心 48² 方块位移 9 px，背景 0.5 px）")
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float64)
    mag = np.full((128, 128), 0.5)
    obj = (xx > 40) & (xx < 88) & (yy > 40) & (yy < 88)
    mag[obj] = 9.0
    mask, thr = derive_mask(mag)
    inside = mask.astype(bool)
    recall = float((inside & obj).sum()) / float(obj.sum())
    print("    阈值 thr=%.2f px  掩码占比=%.3f  目标覆盖率=%.1f%%"
          % (thr, float(mask.mean()), 100 * recall))
    print("    掩码内 mi=%.3f  掩码外 mi=%.3f  -> %s"
          % (motion_index(mag, mask), motion_index(mag, 1.0 - mask),
             route_code_style(motion_index(mag, mask), motion_index(mag, 1.0 - mask))))
    print("    （掩码经膨胀后含少量背景像素，mi_target 会略低于 9/10）")

    # ---- 3) 路由判定边界 ----
    print("\n[3] 路由规则对比（chain = route_code_style，quad = route_from_indices）：")
    print("    %-22s %-22s %-8s %-8s" % ("mi_target / mi_bg", "", "chain", "quad"))
    for mt, mb in [(0.0, 0.0), (0.69, 0.69), (0.70, 0.69), (0.70, 0.70), (0.69, 0.70)]:
        q = route_from_indices(mt, mb)
        print("    %.2f / %.2f%s%-8s %-8s"
              % (mt, mb, " " * 8, route_code_style(mt, mb), q if q else "None"))
