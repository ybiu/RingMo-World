# -*- coding: utf-8 -*-
"""插帧评测：逐帧 PSNR / SSIM / MAE + FID / FVD + copy 基线。

评测口径
--------
- 序列目录布局 ``<root>/<regime>/<province>/<city>/{1..32}.jpg``
- 条件帧 ``8i+1 … 8i+4``，目标帧 ``8i+5 … 8i+8``（i = 0..3，共 4 组）
- **copy 基线**：直接用 ``8i+4`` 当作 ``8i+8``
- **两端插值方法**（RIFE 等）：用 ``8i+4``（首）与 ``8i+8``（末）插出中间，
  取中间帧（= ``8i+6``）与 GT ``8i+6`` 比较
- FID 用 InceptionV3 2048 维特征，图像 resize 到 **宽 512 × 高 256**
- FVD 用 I3D ``avg_pool`` 特征（1024 维），5 帧一组

本脚本提供
----------
1. 自包含的逐帧指标：PSNR / SSIM / MAE（numpy + opencv + scikit-image）。
2. copy 基线，用上面的口径，给任何方法一把平凡尺子。
3. FID / FVD（可选）。

FID / FVD 依赖外部 `fid-metrics` 包与 I3D 权重（`i3d_pretrained_400.pt`），
需自行准备并通过参数传入；未提供时只算逐帧指标。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from typing import List, Tuple

import cv2
import numpy as np

# 评测口径常量
N_GROUPS = 4
COND_LAST = 4          # 8i+4 —— 条件末帧，copy 基线用它当 8i+8
GT_LAST = 8            # 8i+8
GT_MID = 6             # 8i+6 —— 两端插值方法取这一帧比较
FID_RESIZE = (512, 256)  # (宽, 高) —— rife_eval.py L97-98


# ---------------------------------------------------------------------------
# 数据收集
# ---------------------------------------------------------------------------
def collect_seqs(root: str) -> List[str]:
    """按 ``<root>/<regime>/<province>/<city>/`` 收集序列目录。"""
    out = []
    for dirpath, dirnames, files in os.walk(root):
        if any(f.endswith(".jpg") for f in files):
            out.append(dirpath)
    return sorted(out)


def frame_path(seq_dir: str, idx: int) -> str:
    return os.path.join(seq_dir, "%d.jpg" % idx)


_IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def read_frame(path: str, video_frame: int = 0) -> np.ndarray | None:
    """读一帧为 HxWx3 uint8 RGB。

    - 图像（jpg/png/…）直接读；
    - 视频（mp4/…）用 VideoCapture 取第 ``video_frame`` 帧（0-indexed）。

    `run_prediction.py` 输出的是 mp4（9 帧：0-3 条件、4-8 预测），
    `run_months.py` 输出的是 png 序列，两者都要支持。
    """
    if not os.path.exists(path):
        return None
    if path.lower().endswith(_IMG_EXT):
        im = cv2.imread(path)
        return None if im is None else cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    cap = cv2.VideoCapture(path)
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, video_frame)
        ok, f = cap.read()
        return cv2.cvtColor(f, cv2.COLOR_BGR2RGB) if ok else None
    finally:
        cap.release()


# ---------------------------------------------------------------------------
# 自包含指标
# ---------------------------------------------------------------------------
def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse == 0:
        return float("inf")
    return 10.0 * np.log10(255.0 ** 2 / mse)


_SSIM_IMPL = None


def _ssim_numpy(a: np.ndarray, b: np.ndarray, win: int = 7,
                data_range: float = 255.0) -> float:
    """SSIM，按 skimage.metrics.structural_similarity 的**默认参数**实现：
    win_size=7、gaussian_weights=False（均匀窗口）、use_sample_covariance=True。

    仅为「没装 scikit-image 时也能跑」而存在，**未与 skimage 做数值对比验证**。
    正式数字请装 scikit-image。
    """
    from numpy.lib.stride_tricks import sliding_window_view

    a = a.astype(np.float64)
    b = b.astype(np.float64)
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    aw = sliding_window_view(a, (win, win))
    bw = sliding_window_view(b, (win, win))
    n = win * win
    mu_a = aw.mean((-1, -2))
    mu_b = bw.mean((-1, -2))
    saa = aw.var((-1, -2), ddof=1)
    sbb = bw.var((-1, -2), ddof=1)
    sab = ((aw - mu_a[..., None, None]) * (bw - mu_b[..., None, None])).sum((-1, -2)) / (n - 1)
    num = (2 * mu_a * mu_b + c1) * (2 * sab + c2)
    den = (mu_a ** 2 + mu_b ** 2 + c1) * (saa + sbb + c2)
    return float((num / den).mean())


def ssim(a_gray: np.ndarray, b_gray: np.ndarray):
    """返回 (ssim 值, 实现名)。优先 skimage。"""
    global _SSIM_IMPL
    if _SSIM_IMPL is None:
        try:
            from skimage.metrics import structural_similarity as _s  # noqa: F401
            _SSIM_IMPL = "skimage"
        except ImportError:
            _SSIM_IMPL = "numpy-fallback"
            print("[警告] 未安装 scikit-image，SSIM 改用按 skimage 默认参数实现的 fallback；"
                  "该 fallback 未与 skimage 做数值对比验证，正式数字请装 scikit-image。",
                  flush=True)
    if _SSIM_IMPL == "skimage":
        from skimage.metrics import structural_similarity as ssim_fn
        return float(ssim_fn(a_gray, b_gray)), _SSIM_IMPL
    return _ssim_numpy(a_gray, b_gray), _SSIM_IMPL


def frame_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    """pred / gt: HxWx3 uint8（RGB）。"""
    if pred.shape != gt.shape:
        pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]))
    p = pred.astype(np.float32)
    g = gt.astype(np.float32)
    s, impl = ssim(cv2.cvtColor(pred, cv2.COLOR_RGB2GRAY),
                   cv2.cvtColor(gt, cv2.COLOR_RGB2GRAY))
    return {
        "mae": float(np.abs(p - g).mean()),
        "psnr": psnr(pred, gt),
        "ssim": s,
        "_ssim_impl": impl,
    }


def eval_copy_baseline(root: str, seqs: List[str]) -> dict:
    """copy 基线：用 8i+4 当 8i+8（rife_eval.py 注释口径）。"""
    per_frame = {k: {"mae": [], "psnr": [], "ssim": [], "_ssim_impl": []}
                 for k in range(N_GROUPS)}
    n = 0
    for seq in seqs:
        for i in range(N_GROUPS):
            a = read_frame(frame_path(seq, 8 * i + COND_LAST))
            g = read_frame(frame_path(seq, 8 * i + GT_LAST))
            if a is None or g is None:
                continue
            m = frame_metrics(a, g)
            for k in per_frame[i]:
                per_frame[i][k].append(m[k])
            n += 1
    return _summarize(per_frame, n)


def eval_mid_frame(root: str, seqs: List[str], pred_root: str, tag: str,
                   pred_name: str, pred_video_frame: int = 0) -> dict:
    """两端插值方法：比较 8i+6（中间帧）。

    pred_name 里可用 ``{g}`` 代表组号。
    """
    per_frame = {k: {"mae": [], "psnr": [], "ssim": [], "_ssim_impl": []}
                 for k in range(N_GROUPS)}
    n = 0
    missing = 0
    for seq in seqs:
        rel = os.path.relpath(seq, root)
        for i in range(N_GROUPS):
            g = read_frame(frame_path(seq, 8 * i + GT_MID))
            cand = os.path.join(pred_root, rel, pred_name.format(g=i))
            p = read_frame(cand, pred_video_frame)
            if p is None:
                missing += 1
                continue
            if g is None:
                continue
            m = frame_metrics(p, g)
            for k in per_frame[i]:
                per_frame[i][k].append(m[k])
            n += 1
    res = _summarize(per_frame, n)
    res["missing_pred"] = missing
    return res


def _summarize(per_frame: dict, n: int) -> dict:
    out = {"n": n}
    impls = set()
    for k, v in per_frame.items():
        out["g%d" % k] = {m: (float(np.mean(vals)) if vals else None)
                          for m, vals in v.items() if not m.startswith("_")}
        out["g%d" % k]["n"] = len(v["mae"])
        impls.update(v.get("_ssim_impl", []))
    allv = {m: [x for k in per_frame for x in per_frame[k][m]]
            for m in ("mae", "psnr", "ssim")}
    out["mean"] = {m: (float(np.mean(vals)) if vals else None) for m, vals in allv.items()}
    out["mean"]["n"] = len(allv["mae"])
    # 记录 SSIM 用了哪个实现，便于判断数字口径
    out["ssim_impl"] = sorted(impls)[0] if len(impls) == 1 else sorted(impls)
    return out


# ---------------------------------------------------------------------------
# FID / FVD（需外部依赖）
# ---------------------------------------------------------------------------
def frechet(m1, s1, m2, s2) -> float:
    from scipy import linalg

    d = m1 - m2
    off = np.eye(s1.shape[0]) * 1e-6
    cm = linalg.sqrtm((s1 + off).dot(s2 + off), disp=False)
    if isinstance(cm, tuple):
        cm = cm[0]
    if np.iscomplexobj(cm):
        cm = cm.real
    return float(d.dot(d) + np.trace(s1) + np.trace(s2) - 2 * np.trace(cm))


def pca_frechet(fp: np.ndarray, fg: np.ndarray, dim: int) -> float:
    """在真值特征上拟合 PCA 后算 Fréchet（缓解秩亏，见 supp_metrics.py）。"""
    mu = fg.mean(0, keepdims=True)
    x = fg - mu
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    comp = vt[:dim]
    zp = (fp - mu) @ comp.T
    zg = x @ comp.T
    return frechet(zg.mean(0), np.cov(zg, rowvar=False),
                   zp.mean(0), np.cov(zp, rowvar=False))


def fid_fvd(root: str, seqs: List[str], pred_root: str, pred_name: str,
            fid_metrics_dir: str, i3d: str, device: str = "cuda",
            pca_dim: int = 0, pred_video_frame: int = 0) -> dict:
    """FID（单帧，512×256）与 FVD（5 帧 clip）。

    外部依赖：``fid_metrics`` 包（build_inception / build_inception3d /
    postprocess_i2d_pred / calculate_fid）与 I3D 权重。
    """
    import sys

    import torch

    if fid_metrics_dir not in sys.path:
        sys.path.insert(0, fid_metrics_dir)
    from fid_metrics import (build_inception, build_inception3d,  # noqa: E402
                             postprocess_i2d_pred)

    inc = build_inception(2048).to(device).eval()
    P, G = [], []
    VP, VG = [], []
    with torch.no_grad():
        for seq in seqs:
            rel = os.path.relpath(seq, root)
            for i in range(N_GROUPS):
                g_raw = read_frame(frame_path(seq, 8 * i + GT_MID))
                p_raw = read_frame(os.path.join(pred_root, rel, pred_name.format(g=i)),
                                   pred_video_frame)
                if g_raw is None or p_raw is None:
                    continue
                p = cv2.resize(p_raw, FID_RESIZE)
                g = cv2.resize(g_raw, FID_RESIZE)
                pt = torch.from_numpy(p.astype(np.float32) / 255).permute(2, 0, 1).unsqueeze(0).to(device)
                gt_t = torch.from_numpy(g.astype(np.float32) / 255).permute(2, 0, 1).unsqueeze(0).to(device)
                P.append(postprocess_i2d_pred(inc(pt)).cpu().numpy().reshape(1, -1))
                G.append(postprocess_i2d_pred(inc(gt_t)).cpu().numpy().reshape(1, -1))

                # FVD：5 帧 clip = 条件末帧 + 4 个目标帧。
                # 只有中间帧（8i+6）用预测替换，其余用 GT —— 与 rife_eval.py 的口径一致
                # （RIFE 只插中间帧，两端是已知帧）。
                clip_p, clip_g = [], []
                ok = True
                for idx in (8 * i + COND_LAST, 8 * i + 5, 8 * i + 6, 8 * i + 7, 8 * i + GT_LAST):
                    gg = read_frame(frame_path(seq, idx))
                    cp = p_raw if idx == 8 * i + GT_MID else gg
                    if gg is None or cp is None:
                        ok = False
                        break
                    clip_g.append(cv2.resize(gg, (224, 224)))
                    clip_p.append(cv2.resize(cp, (224, 224)))
                if ok:
                    VP.append(np.stack(clip_p))
                    VG.append(np.stack(clip_g))

    res = {}
    if not P:
        res["error"] = "没有可配对的预测帧"
        return res
    fp, fg = np.concatenate(P, 0), np.concatenate(G, 0)
    res["fid"] = frechet(fg.mean(0), np.cov(fg, rowvar=False),
                         fp.mean(0), np.cov(fp, rowvar=False))
    res["fid_n"] = int(fp.shape[0])
    if pca_dim and pca_dim < fp.shape[0]:
        res["fid_pca%d" % pca_dim] = pca_frechet(fp, fg, pca_dim)

    if VP:
        i3d_model = build_inception3d(i3d).to(device).eval()
        feats_p, feats_g = [], []
        with torch.no_grad():
            for arr_p, arr_g in zip(VP, VG):
                for arr, dst in ((arr_p, feats_p), (arr_g, feats_g)):
                    x = torch.from_numpy(arr).permute(3, 0, 1, 2).unsqueeze(0).float()
                    x = (x / 127.5 - 1.0).to(device)
                    f = i3d_model.extract_features(x)
                    f = f.reshape(f.shape[0], f.shape[1], -1).mean(dim=-1)
                    dst.append(f.cpu().numpy())
        vp, vg = np.concatenate(feats_p, 0), np.concatenate(feats_g, 0)
        res["fvd"] = frechet(vg.mean(0), np.cov(vg, rowvar=False),
                             vp.mean(0), np.cov(vp, rowvar=False))
        res["fvd_n"] = int(vp.shape[0])
        if pca_dim and pca_dim < vp.shape[0]:
            res["fvd_pca%d" % pca_dim] = pca_frechet(vp, vg, pca_dim)
    return res


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="GT 序列根目录（<regime>/<province>/<city>/）")
    ap.add_argument("--pred-root", default="", help="预测结果根目录（缺省则只跑 copy 基线）")
    ap.add_argument("--pred-name", default="predict_{g}.mp4",
                    help="组内预测文件名，{g} 会被替换成组号")
    ap.add_argument("--pred-video-frame", type=int, default=0,
                    help="预测是视频时取第几帧（0-indexed）。run_prediction.py 输出 9 帧"
                         "（0-3 条件、4-8 预测），中间帧 8i+6 对应组内 index 5")
    ap.add_argument("--tag", default="pred")
    ap.add_argument("--out", default="", help="结果 JSON 输出路径")
    ap.add_argument("--skip-copy", action="store_true")
    ap.add_argument("--fid-metrics-dir", default="", help="外部 fid-metrics 包目录（给出才算 FID/FVD）")
    ap.add_argument("--i3d", default="", help="I3D 权重 i3d_pretrained_400.pt")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--pca-dim", type=int, default=0, help=">0 时额外给 PCA 降维后的 Fréchet")
    args = ap.parse_args()

    seqs = collect_seqs(args.root)
    if not seqs:
        raise SystemExit("在 %s 下没找到含 .jpg 的序列目录" % args.root)
    print("[数据] %d 条序列" % len(seqs), flush=True)

    res = {"tag": args.tag, "root": args.root, "n_seq": len(seqs)}

    if not args.skip_copy:
        res["copy_baseline"] = eval_copy_baseline(args.root, seqs)
        m = res["copy_baseline"]["mean"]
        print("[copy 基线] 8i+4 当 8i+8  n=%d  MAE=%.2f  PSNR=%.2f  SSIM=%.4f"
              % (m["n"], m["mae"], m["psnr"], m["ssim"]), flush=True)

    if args.pred_root:
        res["mid_frame"] = eval_mid_frame(args.root, seqs, args.pred_root,
                                         args.tag, args.pred_name,
                                         args.pred_video_frame)
        m = res["mid_frame"]["mean"]
        if m["n"]:
            print("[%s] 中间帧 8i+6  n=%d  MAE=%.2f  PSNR=%.2f  SSIM=%.4f  (缺预测 %d)"
                  % (args.tag, m["n"], m["mae"], m["psnr"], m["ssim"],
                     res["mid_frame"].get("missing_pred", 0)), flush=True)
        else:
            print("[%s] 没有可配对的预测帧" % args.tag, flush=True)

    if args.fid_metrics_dir:
        if not args.pred_root:
            raise SystemExit("--fid-metrics-dir 需要同时给 --pred-root")
        res["fid_fvd"] = fid_fvd(args.root, seqs, args.pred_root, args.pred_name,
                                 args.fid_metrics_dir, args.i3d, args.device,
                                 args.pca_dim, args.pred_video_frame)
        print("[FID/FVD]", json.dumps(res["fid_fvd"], indent=1), flush=True)

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1, ensure_ascii=False)
        print("[写出]", args.out)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
