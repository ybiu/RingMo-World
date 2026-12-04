# -*- coding: utf-8 -*-
"""Step 2: cloud diagnostics, co-registration check, and radiometric summary.

Reads the working-resolution PNGs written by step1_downsample.py and prints:
  1. Cloud/haze score per date (brightness + low saturation + low variance)
  2. Integer-pixel shift relative to a reference date (phase correlation)
  3. Per-channel radiometric stats (mean, std, P1, P99, contrast)

Configuration via environment variables:
  WORK_SIZE   working resolution used in step1 (default: 1024)
  REF_DATE    reference date for co-registration (default: last date in list)
              Set to a specific date, e.g. "20231127", or leave unset to
              use the lexicographically last date auto-discovered in work/.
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


# ---------------------------------------------------------------------------
# Discover dates from work/ directory
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def load(d):
    return np.asarray(
        Image.open(os.path.join(WORK, "%s_%d.png" % (d, WORK_SIZE))).convert("RGB"),
        dtype=np.float32,
    ) / 255.0


def cloud_score(a):
    """Return (cloud_fraction, mean_saturation, mean_local_variance)."""
    mx = a.max(2)
    mn = a.min(2)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    # Approximate 5×5 local variance
    g = a.mean(2)
    k = 5
    pad = np.pad(g, k // 2, mode="edge")
    acc = np.zeros_like(g)
    for dy in range(k):
        for dx in range(k):
            acc += pad[dy:dy + g.shape[0], dx:dx + g.shape[1]]
    mu = acc / (k * k)
    acc2 = np.zeros_like(g)
    for dy in range(k):
        for dx in range(k):
            v = pad[dy:dy + g.shape[0], dx:dx + g.shape[1]]
            acc2 += (v - mu) ** 2
    var = acc2 / (k * k)
    cloud = (mx > 0.80) & (sat < 0.12) & (var < 0.0008)
    return float(cloud.mean()), float(sat.mean()), float(var.mean())


def phase_shift(a, b):
    """Return integer (dy, dx) shift of b relative to a via phase correlation."""
    for arr in (a, b):
        if arr.ndim == 3:
            arr = arr.mean(2)
    ga, gb = a.mean(2) if a.ndim == 3 else a, b.mean(2) if b.ndim == 3 else b
    ga = ga - ga.mean()
    gb = gb - gb.mean()
    win = np.outer(np.hanning(ga.shape[0]), np.hanning(ga.shape[1]))
    F = np.fft.fft2(ga * win) * np.conj(np.fft.fft2(gb * win))
    F /= np.maximum(np.abs(F), 1e-9)
    c = np.fft.ifft2(F).real
    dy, dx = np.unravel_index(np.argmax(c), c.shape)
    if dy > ga.shape[0] // 2:
        dy -= ga.shape[0]
    if dx > ga.shape[1] // 2:
        dx -= ga.shape[1]
    return int(dy), int(dx), float(c.max())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    dates = discover_dates()
    ref_date = os.environ.get("REF_DATE", dates[-1])
    if ref_date not in dates:
        sys.exit("REF_DATE=%r not found in work/ — available: %s" % (ref_date, dates))

    ref = load(ref_date)
    out_path = os.path.join(BASE, "work", "report_diagnose.txt")
    header = "date      mean   std   P1   P99  contrast  cloud%  sat    var       shift(dy,dx)"
    rows = []
    print(header)
    for d in dates:
        a = load(d)
        p1 = np.percentile(a, 1)
        p99 = np.percentile(a, 99)
        cs, sat, var = cloud_score(a)
        dy, dx, _ = phase_shift(ref, a)
        row = ("%s  %5.1f %5.1f %4.0f %4.0f   %5.0f    %5.2f  %.3f  %.5f  (%d,%d)"
               % (d, a.mean() * 255, a.std() * 255, p1 * 255, p99 * 255,
                  (p99 - p1) * 255, cs * 100, sat, var, dy, dx))
        print(row)
        rows.append(row)

    with open(out_path, "w") as f:
        f.write("reference date: %s\n" % ref_date)
        f.write(header + "\n")
        for r in rows:
            f.write(r + "\n")
    print("\nReport written to: %s" % out_path)


if __name__ == "__main__":
    main()
