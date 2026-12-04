# -*- coding: utf-8 -*-
"""Step 1: downsample raw scene imagery to working resolution + crop native-res previews.

Given a directory of multi-temporal GeoTIFFs (or PNGs) of the same scene,
produces:
  work/<date>_1024.png    full scene at 1024²  (used for generation)
  work/<date>_2048.png    full scene at 2048²  (optional higher-res copy)
  preview/crop_<date>_<tag>.png
      native-resolution crops (5 positions: corners + centre) for cloud and
      co-registration checks

Configuration via environment variables:
  OPTICAL_TIF_DIR   directory containing the input rasters (default: ./raw_tif)
  TIFF_PATTERN       glob pattern relative to OPTICAL_TIF_DIR
                     (default: "*.tif"; set "*.png" if inputs are PNG)
  DATES              comma-separated acquisition dates (default: auto-discover
                     from filenames, first 8-digit group)
  WORK_SIZE          working resolution (default: 1024; also writes ×2 of this)
  CROP_SIZE          native-res crop size (default: 1024)

Example — Chengdu demo (5 anchors from Google Earth wayback rasters):
  OPTICAL_TIF_DIR=raw_tif python scripts/preprocess/step1_downsample.py
"""
import glob
import os
import re
import sys

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
SRC = os.environ.get("OPTICAL_TIF_DIR", os.path.join(BASE, "raw_tif"))
WORK = os.path.join(BASE, "work")
PREV = os.path.join(BASE, "preview")

TIFF_PATTERN = os.environ.get("TIFF_PATTERN", "*.tif")
WORK_SIZE = int(os.environ.get("WORK_SIZE", "1024"))
CROP_SIZE = int(os.environ.get("CROP_SIZE", "1024"))


def discover():
    """Find input rasters and their dates.

    Returns a list of (date, path) sorted by date. The date is the first
    8-digit run in the filename (e.g. wayback_20200229_... → 20200229).
    """
    files = sorted(glob.glob(os.path.join(SRC, TIFF_PATTERN)))
    if not files:
        sys.exit("No files matching %r under %s — set OPTICAL_TIF_DIR / TIFF_PATTERN."
                 % (TIFF_PATTERN, SRC))
    out = []
    for f in files:
        m = re.search(r"(\d{8})", os.path.basename(f))
        if not m:
            print("  skipping (no 8-digit date in name): %s" % f, file=sys.stderr)
            continue
        out.append((m.group(1), f))
    out.sort()
    return out


def main():
    dates_env = os.environ.get("DATES", "").strip()
    if dates_env:
        wanted = [d.strip() for d in dates_env.split(",") if d.strip()]
        items = [(d, None) for d in wanted]  # paths resolved by pattern below
        # Re-attach paths from discovery where available
        found = dict(discover())
        items = [(d, found.get(d)) for d in wanted]
        missing = [d for d, p in items if p is None]
        if missing:
            sys.exit("DATES specified %s but no matching file found under %s with pattern %r"
                     % (missing, SRC, TIFF_PATTERN))
    else:
        items = discover()

    os.makedirs(WORK, exist_ok=True)
    os.makedirs(PREV, exist_ok=True)

    print("date       mean   std   p99   size")
    for d, path in items:
        im = Image.open(path).convert("RGB")
        W, H = im.size

        for n in (WORK_SIZE, WORK_SIZE * 2):
            out = os.path.join(WORK, "%s_%d.png" % (d, n))
            if not os.path.exists(out):
                im.resize((n, n), Image.LANCZOS).save(out, optimize=True)

        # Native-resolution crops: 4 corners + centre, each CROP_SIZE²
        xs = [CROP_SIZE // 2, W - CROP_SIZE - CROP_SIZE // 2,
              CROP_SIZE // 2, W - CROP_SIZE - CROP_SIZE // 2, W // 2 - CROP_SIZE // 2]
        ys = [CROP_SIZE // 2, CROP_SIZE // 2,
              H - CROP_SIZE - CROP_SIZE // 2, H - CROP_SIZE - CROP_SIZE // 2,
              H // 2 - CROP_SIZE // 2]
        tags = ["tl", "tr", "bl", "br", "c"]
        for tag, x, y in zip(tags, xs, ys):
            x, y = max(0, x), max(0, y)
            out = os.path.join(PREV, "crop_%s_%s.png" % (d, tag))
            if not os.path.exists(out):
                im.crop((x, y, x + CROP_SIZE, y + CROP_SIZE)).save(out)

        a = np.asarray(Image.open(os.path.join(WORK, "%s_%d.png" % (d, WORK_SIZE))),
                       dtype=np.float32)
        print("%s  %5.1f  %5.1f  %4.0f  %dx%d" %
              (d, a.mean(), a.std(), np.percentile(a, 99), W, H))
    print("done: %d dates -> %s" % (len(items), WORK))


if __name__ == "__main__":
    main()
