#!/usr/bin/env python3
"""
Reproducible ROIAlign geometric mapping self-test.

Goal:
  Verify bbox -> feature map ROIAlign sampling/mapping is EXACT (not "looks ok").

Design:
  1) Build a synthetic feature map that encodes coordinates:
       ch0 = x (pixel coord), ch1 = y (pixel coord)
     Under bilinear sampling + average, the ROIAlign output should equal the mean
     of the sampled (x,y) coordinates (up to floating error), which we can compute.

  2) Run torchvision.ops.roi_align with the SAME key params used in this repo:
       spatial_scale=1.0, aligned=True (as in my_ov_textquery/sample_feature_rn)

  3) Compute the expected ROIAlign pooled values by explicitly enumerating the
     sampling points used by ROIAlign (Detectron2-style aligned=True definition).

Outputs:
  - Prints error statistics (max/mean abs error) across random boxes.
  - Optionally writes a debug PNG that shows the ROI and sampling points.

This file is intentionally standalone so you can revert all other debug code and
still reproduce mapping verification anytime.
"""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from typing import Tuple

import torch
import torchvision
from torchvision.utils import draw_bounding_boxes, save_image


@dataclass
class RoiAlignParams:
    pooled_h: int = 7
    pooled_w: int = 7
    sampling_ratio: int = 2
    spatial_scale: float = 1.0
    aligned: bool = True


def _roi_align_sample_points_1d(
    roi_start: float,
    roi_end: float,
    pooled_bins: int,
    sampling_ratio: int,
    aligned: bool,
    legacy_force_min_size: bool,
) -> torch.Tensor:
    """
    Return sample positions along one axis in input pixel coordinates.

    This follows the commonly used ROIAlign definition:
      - If aligned=True: shift ROI by -0.5 (Detectron2-style).
      - If aligned=False: legacy behavior with min size clamp to 1.0 pixel.

    Note:
      We keep this explicit on purpose to detect any systematic mismatch
      (e.g., off-by-0.5, using unpadded size, wrong scale, etc.).
    """
    if aligned:
        roi_start = roi_start - 0.5
        roi_end = roi_end - 0.5

    roi_size = roi_end - roi_start
    if (not aligned) and legacy_force_min_size:
        roi_size = max(roi_size, 1.0)
    else:
        roi_size = max(roi_size, 1e-6)

    bin_size = roi_size / float(pooled_bins)

    if sampling_ratio > 0:
        n = sampling_ratio
    else:
        # adaptive: ceil(roi_size / pooled_bins)
        n = int(math.ceil(roi_size / float(pooled_bins)))
        n = max(n, 1)

    # (bin_idx, sample_idx) -> position
    # sample at (sample_idx + 0.5) / n within each bin.
    bin_idx = torch.arange(pooled_bins, dtype=torch.float32)
    sample_idx = torch.arange(n, dtype=torch.float32)
    # shape: [pooled_bins, n]
    pos = roi_start + (bin_idx[:, None] + (sample_idx[None, :] + 0.5) / float(n)) * bin_size
    return pos  # [pooled_bins, n]


def expected_roi_align_xy_mean(
    boxes_xyxy: torch.Tensor,
    params: RoiAlignParams,
    legacy_force_min_size: bool = True,
) -> torch.Tensor:
    """
    Compute expected mean (x,y) of ROIAlign samples for coordinate-encoded feature map.

    Returns:
      Tensor [N, 2, pooled_h, pooled_w] where channel0 is expected x-mean and
      channel1 is expected y-mean at each pooled bin.
    """
    assert boxes_xyxy.ndim == 2 and boxes_xyxy.shape[1] == 4
    N = boxes_xyxy.shape[0]
    out = torch.empty((N, 2, params.pooled_h, params.pooled_w), dtype=torch.float32)

    for i in range(N):
        x1, y1, x2, y2 = [float(v) for v in boxes_xyxy[i].tolist()]
        # Apply spatial_scale (kept for completeness; in this repo it's 1.0)
        x1 *= params.spatial_scale
        x2 *= params.spatial_scale
        y1 *= params.spatial_scale
        y2 *= params.spatial_scale

        xs = _roi_align_sample_points_1d(
            x1, x2, params.pooled_w, params.sampling_ratio, params.aligned, legacy_force_min_size
        )  # [pw, nx]
        ys = _roi_align_sample_points_1d(
            y1, y2, params.pooled_h, params.sampling_ratio, params.aligned, legacy_force_min_size
        )  # [ph, ny]

        # expected mean per bin is mean of sample positions in that bin
        x_mean = xs.mean(dim=1)  # [pw]
        y_mean = ys.mean(dim=1)  # [ph]

        # Broadcast to grid [ph, pw]
        out[i, 0] = x_mean[None, :].repeat(params.pooled_h, 1)
        out[i, 1] = y_mean[:, None].repeat(1, params.pooled_w)

    return out


def build_coord_feature_map(H: int, W: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """
    Feature map with ch0=x, ch1=y in pixel coords.
    Shape: [1, 2, H, W]
    """
    yy, xx = torch.meshgrid(
        torch.arange(H, device=device, dtype=dtype),
        torch.arange(W, device=device, dtype=dtype),
        indexing="ij",
    )
    feat = torch.stack([xx, yy], dim=0).unsqueeze(0)  # [1,2,H,W]
    return feat


def random_boxes_xyxy(
    num: int,
    H: int,
    W: int,
    device: torch.device,
    min_size: float = 5.0,
    seed: int = 0,
) -> torch.Tensor:
    """
    Random valid xyxy boxes in pixel coords.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    x1 = torch.rand(num, generator=g) * (W - min_size - 1)
    y1 = torch.rand(num, generator=g) * (H - min_size - 1)
    w = min_size + torch.rand(num, generator=g) * (W - min_size - 1 - x1)
    h = min_size + torch.rand(num, generator=g) * (H - min_size - 1 - y1)
    x2 = x1 + w
    y2 = y1 + h
    boxes = torch.stack([x1, y1, x2, y2], dim=1).to(device=device, dtype=torch.float32)
    return boxes


def run_once(
    H: int,
    W: int,
    num_boxes: int,
    params: RoiAlignParams,
    seed: int,
    out_dir: str | None,
    write_debug_png: bool,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32

    feat = build_coord_feature_map(H, W, device=device, dtype=dtype)
    boxes = random_boxes_xyxy(num_boxes, H, W, device=device, seed=seed)

    # torchvision roi_align expects list[Tensor[K,4]] rois per image
    pooled = torchvision.ops.roi_align(
        feat,
        [boxes.to(dtype=feat.dtype)],
        output_size=(params.pooled_h, params.pooled_w),
        spatial_scale=params.spatial_scale,
        sampling_ratio=params.sampling_ratio,
        aligned=params.aligned,
    )  # [sumK, C, ph, pw] -> [K,2,ph,pw]

    expected = expected_roi_align_xy_mean(
        boxes_xyxy=boxes.detach().cpu(),
        params=params,
        legacy_force_min_size=True,
    ).to(device=device, dtype=pooled.dtype)

    diff = (pooled - expected).abs()
    max_err = diff.max().item()
    mean_err = diff.mean().item()

    print("=== ROIAlign mapping self-test ===")
    print(f"device={device}  HxW={H}x{W}  boxes={num_boxes}")
    print(
        f"params: output_size=({params.pooled_h},{params.pooled_w})  "
        f"sampling_ratio={params.sampling_ratio}  spatial_scale={params.spatial_scale}  aligned={params.aligned}"
    )
    print(f"abs_err: max={max_err:.6g}  mean={mean_err:.6g}")

    if write_debug_png:
        if out_dir is None:
            out_dir = os.path.join(os.getcwd(), "output", "roi_align_selftest")
        os.makedirs(out_dir, exist_ok=True)

        # Make a blank image and draw one ROI + sampling points for visual intuition.
        # This is auxiliary only; the numeric error above is the real verdict.
        img = torch.zeros((3, H, W), dtype=torch.uint8)
        b0 = boxes[0].detach().cpu()
        # Draw ROI bbox
        img2 = draw_bounding_boxes(img, b0[None, :].to(torch.int64), colors="red", width=2)

        # Render sampling points for the first ROI on a single channel
        x1, y1, x2, y2 = [float(v) for v in b0.tolist()]
        xs = _roi_align_sample_points_1d(x1, x2, params.pooled_w, params.sampling_ratio, params.aligned, True)
        ys = _roi_align_sample_points_1d(y1, y2, params.pooled_h, params.sampling_ratio, params.aligned, True)
        # Plot points as green pixels (clipped into image)
        img_points = img2.clone()
        for ph in range(params.pooled_h):
            for pw in range(params.pooled_w):
                # all samples within this bin (cartesian product)
                for yy in ys[ph].tolist():
                    for xx in xs[pw].tolist():
                        xi = int(round(xx))
                        yi = int(round(yy))
                        if 0 <= xi < W and 0 <= yi < H:
                            img_points[1, yi, xi] = 255  # green

        path = os.path.join(out_dir, f"roi_align_samples_seed{seed}.png")
        save_image(img_points.float() / 255.0, path)
        print(f"wrote: {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", type=int, default=64)
    ap.add_argument("--W", type=int, default=80)
    ap.add_argument("--num-boxes", type=int, default=64)
    ap.add_argument("--pooled-h", type=int, default=7)
    ap.add_argument("--pooled-w", type=int, default=7)
    ap.add_argument("--sampling-ratio", type=int, default=2)
    ap.add_argument("--spatial-scale", type=float, default=1.0)
    ap.add_argument("--aligned", action="store_true", default=True)
    ap.add_argument("--no-aligned", action="store_false", dest="aligned")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=str, default=None)
    ap.add_argument("--write-debug-png", action="store_true", default=False)
    args = ap.parse_args()

    params = RoiAlignParams(
        pooled_h=args.pooled_h,
        pooled_w=args.pooled_w,
        sampling_ratio=args.sampling_ratio,
        spatial_scale=args.spatial_scale,
        aligned=args.aligned,
    )
    run_once(
        H=args.H,
        W=args.W,
        num_boxes=args.num_boxes,
        params=params,
        seed=args.seed,
        out_dir=args.out_dir,
        write_debug_png=args.write_debug_png,
    )


if __name__ == "__main__":
    main()

