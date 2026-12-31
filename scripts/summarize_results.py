#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Summarize a shoal_v2 shoals.csv against an image directory.

For a *positive* set (each image contains >=1 shoal) the "images with >=1
detection" fraction is the image-level recall; for a *negative* set it is the
image-level false-positive rate. The same numbers are used in
docs/evaluation_results_zh.md.

Usage:
    python scripts/summarize_results.py --images DIR --csv OUT/shoals.csv --name pos
"""
from __future__ import annotations

import argparse
import csv
import os
import statistics as st
from collections import Counter

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def list_images(directory: str, recursive: bool) -> list[str]:
    if recursive:
        it = (f for _, _, fs in os.walk(directory) for f in fs)
    else:
        it = (f for f in os.listdir(directory))
    return sorted(f for f in it if os.path.splitext(f)[1].lower() in IMAGE_EXTS)


def main() -> int:
    ap = argparse.ArgumentParser(description="Summarize shoal_v2 results.")
    ap.add_argument("--images", required=True, help="image directory")
    ap.add_argument("--csv", required=True, help="path to shoals.csv")
    ap.add_argument("--name", default="", help="set name for display")
    ap.add_argument("--recursive", action="store_true")
    args = ap.parse_args()

    images = list_images(args.images, args.recursive)
    counts: Counter = Counter()
    with open(args.csv, encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            counts[row["image"]] += 1

    n = len(images)
    if n == 0:
        print(f"[{args.name}] no images found in {args.images}")
        return 2

    arr = [counts.get(f, 0) for f in images]
    hit = sum(1 for v in arr if v > 0)
    missed = [f for f in images if counts.get(f, 0) == 0]
    print(f"[{args.name}] images: {n}")
    print(f"  images with >=1 detection : {hit}/{n} = {hit / n * 100:.1f}%")
    print(f"  detections per image      : median {st.median(arr):.0f}, "
          f"mean {sum(arr) / n:.1f}, max {max(arr)}")
    print(f"  images with 0 detections  : {len(missed)}")
    if missed and len(missed) <= 50:
        print("  missed: " + ", ".join(missed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
