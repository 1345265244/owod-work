#!/usr/bin/env python3
"""
Read obj_iou_objness_log.csv and report Pearson correlation between max_iou and
objectness for rows with tag == "pos".

Usage:
  python tools/analyze_obj_iou_pos_corr.py
  python tools/analyze_obj_iou_pos_corr.py path/to/obj_iou_objness_log.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="Pearson r (max_iou vs objectness) for tag=pos rows.")
    parser.add_argument(
        "csv_path",
        nargs="?",
        default=os.getenv("OBJ_IOU_LOG", "obj_iou_objness_log.csv"),
        help="Path to obj_iou_objness_log.csv (default: OBJ_IOU_LOG env or obj_iou_objness_log.csv)",
    )
    args = parser.parse_args()
    path = args.csv_path

    if not os.path.isfile(path):
        print(f"File not found: {path}", file=sys.stderr)
        return 1

    ious: list[float] = []
    objs: list[float] = []

    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            print("Empty or invalid CSV.", file=sys.stderr)
            return 1
        for row in reader:
            if row.get("tag", "").strip() != "pos":
                continue
            try:
                ious.append(float(row["max_iou"]))
                objs.append(float(row["objectness"]))
            except (KeyError, ValueError):
                continue

    n = len(ious)
    print(f"pos rows: n = {n}")
    if n < 2:
        print("Need at least 2 pos rows for Pearson correlation.")
        return 0

    try:
        import numpy as np
    except ImportError:
        print("numpy is required: pip install numpy", file=sys.stderr)
        return 1

    x = np.asarray(ious, dtype=np.float64)
    y = np.asarray(objs, dtype=np.float64)
    r_mat = np.corrcoef(x, y)
    r = float(r_mat[0, 1])

    print(f"max_iou: mean={x.mean():.6f}, std={x.std(ddof=1):.6f}")
    print(f"objectness: mean={y.mean():.6f}, std={y.std(ddof=1):.6f}")
    print(f"Pearson r (max_iou, objectness) = {r:.6f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
