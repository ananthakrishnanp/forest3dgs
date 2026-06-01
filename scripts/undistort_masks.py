#!/usr/bin/env python3
"""Undistort semantic masks using the same COLMAP camera transform applied
to the RGB images by `colmap image_undistorter`.

Background:
    `colmap image_undistorter` rectifies RGB images from the OPENCV camera
    model (with lens distortion) to a PINHOLE model (no distortion). This
    leaves you with:
        images/                 → undistorted (PINHOLE)
        sparse/0/cameras.txt    → PINHOLE intrinsics
        sparse/0/images.txt     → poses in the new (undistorted) frame
        masks/                  → STILL DISTORTED  ← bug

    When `lift_tree01.py` projects Gaussians (which live in the undistorted
    PINHOLE world) and looks up class IDs in the still-distorted masks, the
    coordinates don't align — at image corners the offset can be 20-50 px
    due to lens distortion. Edge Gaussians get wrong-class votes.

This script applies the *exact* same undistortion to the masks using
NEAREST-NEIGHBOR resampling, so the discrete class IDs (0/155/212/255) are
preserved without bilinear blending creating phantom intermediate values.

Usage:
    python3 undistort_masks.py \\
        --masks_dir          <data>/masks \\
        --distorted_cameras  <captured-before-undistort>/cameras.txt \\
        --pinhole_cameras    <data>/sparse/0/cameras.txt \\
        --output_dir         <data>/masks_undistorted
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


def parse_cameras_txt(path: Path) -> dict:
    """Return {camera_id: (model, w, h, params)}."""
    cams = {}
    for line in path.read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        cam_id = int(parts[0])
        model = parts[1]
        w, h = int(parts[2]), int(parts[3])
        params = [float(x) for x in parts[4:]]
        cams[cam_id] = (model, w, h, params)
    return cams


def build_K(model: str, params: list) -> np.ndarray:
    if model in ("OPENCV", "FULL_OPENCV", "PINHOLE"):
        fx, fy, cx, cy = params[:4]
    elif model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
        f = params[0]
        cx, cy = params[1], params[2]
        fx = fy = f
    else:
        raise ValueError(f"Unsupported camera model: {model}")
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)


def get_distortion(model: str, params: list) -> np.ndarray:
    """Convert COLMAP distortion params → cv2's expected (k1, k2, p1, p2, k3) order."""
    if model == "OPENCV":  # fx, fy, cx, cy, k1, k2, p1, p2
        k1, k2, p1, p2 = params[4:8]
        return np.array([k1, k2, p1, p2, 0.0], dtype=np.float64)
    if model == "FULL_OPENCV":  # ... k1, k2, p1, p2, k3, k4, k5, k6
        return np.array(params[4:12], dtype=np.float64)
    if model == "RADIAL":  # f, cx, cy, k1, k2
        k1 = params[3]
        k2 = params[4] if len(params) > 4 else 0.0
        return np.array([k1, k2, 0, 0, 0], dtype=np.float64)
    if model == "SIMPLE_RADIAL":  # f, cx, cy, k
        return np.array([params[3], 0, 0, 0, 0], dtype=np.float64)
    return np.zeros(5, dtype=np.float64)  # PINHOLE has no distortion


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--masks_dir", required=True, help="Directory of distorted masks")
    ap.add_argument("--distorted_cameras", required=True,
                    help="cameras.txt with the OPENCV (distorted) model "
                         "(captured BEFORE colmap image_undistorter ran)")
    ap.add_argument("--pinhole_cameras", required=True,
                    help="cameras.txt with the PINHOLE (undistorted) model")
    ap.add_argument("--output_dir", required=True,
                    help="Output directory for undistorted masks")
    args = ap.parse_args()

    dist_cams = parse_cameras_txt(Path(args.distorted_cameras))
    pin_cams = parse_cameras_txt(Path(args.pinhole_cameras))
    if not dist_cams or not pin_cams:
        print("ERROR: empty cameras.txt", file=sys.stderr)
        sys.exit(1)

    cam_id = sorted(dist_cams.keys())[0]
    d_model, d_w, d_h, d_params = dist_cams[cam_id]
    p_model, p_w, p_h, p_params = pin_cams[cam_id]

    print(f"Distorted source: {d_model} {d_w}x{d_h}")
    print(f"  intrinsics:     fx={d_params[0]:.2f} fy={d_params[1]:.2f} "
          f"cx={d_params[2]:.2f} cy={d_params[3]:.2f}")
    print(f"  distortion:     {d_params[4:]}")
    print(f"Pinhole target:   {p_model} {p_w}x{p_h}")
    print(f"  intrinsics:     fx={p_params[0]:.2f} fy={p_params[1]:.2f} "
          f"cx={p_params[2]:.2f} cy={p_params[3]:.2f}")

    K_dist = build_K(d_model, d_params)
    dist_coeffs = get_distortion(d_model, d_params)
    K_pin = build_K(p_model, p_params)

    # Build undistortion maps once (they apply to every mask of size d_w×d_h)
    map_x, map_y = cv2.initUndistortRectifyMap(
        K_dist, dist_coeffs, None, K_pin, (p_w, p_h), cv2.CV_32FC1
    )

    masks_dir = Path(args.masks_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(masks_dir.glob("*.png"))
    files = [f for f in files if ".ipynb_checkpoints" not in str(f)]
    if not files:
        print(f"ERROR: no PNGs in {masks_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"\nUndistorting {len(files)} masks → {out_dir}")
    n_done = 0
    for f in files:
        img = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
        if img is None:
            print(f"  skip {f.name}: could not read")
            continue

        # If the mask is at a different resolution than the distorted
        # cameras.txt declares, NEAREST-resize it first so the undistort
        # map applies cleanly.
        if img.shape[:2] != (d_h, d_w):
            img = cv2.resize(img, (d_w, d_h), interpolation=cv2.INTER_NEAREST)

        # NEAREST resampling preserves discrete class IDs (0/155/212/255)
        # — bilinear would create phantom 200/220 values that confuse
        # lift_tree01.py's threshold-based class detection.
        undistorted = cv2.remap(img, map_x, map_y, cv2.INTER_NEAREST)
        cv2.imwrite(str(out_dir / f.name), undistorted)
        n_done += 1
        if n_done % 50 == 0 or n_done == len(files):
            print(f"  [{n_done}/{len(files)}]  {f.name}")

    print(f"\n✓ Undistorted {n_done} masks")
    print(f"  size: {p_w}x{p_h} (matches the undistorted RGB images and the splat's PINHOLE projection)")


if __name__ == "__main__":
    main()
