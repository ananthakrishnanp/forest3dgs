#!/usr/bin/env python3
"""Generate semantic segmentation masks for UE5 tree images.

Produces uint8 grayscale PNGs where pixel value = class ID:
    0 = background  (sky + ground / sand)
    1 = trunk       (woody bark, branches)
    2 = leaves      (foliage, green canopy)

Two segmentation methods are available:
  --method color   Fast HSV colour thresholding + morphological cleanup.
                   Works well for eucalyptus on sand with open sky.
  --method sam     Segment Anything Model (SAM) for higher accuracy.
                   Requires: pip install segment-anything
                   Downloads a ~375 MB model checkpoint on first run.

Usage:
    # Quick colour-based (no extra deps):
    python3 scripts/generate_masks_tree.py \\
        --images data/tree01_prepared/images \\
        --output data/tree01_prepared/masks

    # SAM-based (better quality, needs model download):
    python3 scripts/generate_masks_tree.py \\
        --images data/tree01_prepared/images \\
        --output data/tree01_prepared/masks \\
        --method sam

    # Visualise a few masks for tuning:
    python3 scripts/generate_masks_tree.py \\
        --images data/tree01_prepared/images \\
        --output data/tree01_prepared/masks \\
        --visualise --visualise_n 8

IMPORTANT — for thesis-quality ground truth:
    Re-render from UE 5.4 with the CustomDepth/Stencil pass:
      1. Project Settings → Rendering → enable "Custom Depth-Stencil Pass"
      2. Select trunk mesh → Details → Rendering → Render CustomDepth = ON,
         CustomDepth Stencil Value = 1
      3. Select foliage mesh(es) → same, Stencil Value = 2
      4. In Movie Render Queue add an "Object ID" / stencil render pass
      5. The exported EXR will contain exact per-pixel class IDs
    Then point --images at the stencil images instead of running this script.
"""

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# ── class palette for visualisation ──────────────────────────────────────────
CLASS_NAMES  = {0: "background", 1: "trunk", 2: "leaves"}
CLASS_COLORS = {
    0: (80,  80,  80),    # dark grey  → background
    1: (139, 90,  43),    # brown      → trunk
    2: (60,  140, 60),    # green      → leaves
}


# ─── colour-based segmentation ───────────────────────────────────────────────

def _colour_segment(rgb: np.ndarray) -> np.ndarray:
    """
    HSV colour thresholding tuned for a eucalyptus tree on sandy desert.

    OpenCV HSV ranges:  H 0-180  S 0-255  V 0-255

    Approximate hue ranges (OpenCV notation = half of standard degrees):
      sky        H 90-130, S 10-60,  V >100       (blue-grey)
      sand/ground H 10-25, S 15-60,  V >130       (warm beige)
      leaves      H 25-80, S 18-110, V >70        (grey-green)
      trunk       low-S or warm-H, not sky/leaves  (pale cream/brown)

    Returns uint8 array: 0=bg, 1=trunk, 2=leaves  (same H×W shape as rgb)
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # ── background: sky (bluish, low sat) ──────────────────────────────────
    sky = (H > 90) & (H < 135) & (S < 65) & (V > 90)

    # ── background: sand / ground ────────────────────────────────────────────
    # Bright warm sandy pixels (the main dune floor)
    sand_bright = (S < 60) & (V > 140) & (H < 40)
    # Slightly dimmer sand (grid-shadow areas on dune)
    sand_shadow = (S < 50) & (V > 95) & (V <= 140) & (H < 30)
    # Very low-saturation anything = background (mountain haze, sky horizon)
    low_sat = S < 20

    background = sky | sand_bright | sand_shadow | low_sat

    # ── leaves: grey-green hue, moderate saturation ─────────────────────────
    leaves_raw = (H >= 25) & (H <= 82) & (S >= 22) & (V >= 65)

    # ── trunk: everything remaining that isn't background or leaves ──────────
    # Require some saturation so we don't catch sandy grey areas as trunk
    trunk_raw = ~background & ~leaves_raw & (S >= 15)

    # ── morphological cleanup ────────────────────────────────────────────────
    k3  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k7  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k11 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

    # Remove tiny leaf speckles, then close gaps in canopy
    leaves = leaves_raw.astype(np.uint8)
    leaves = cv2.morphologyEx(leaves, cv2.MORPH_OPEN,  k3)
    leaves = cv2.morphologyEx(leaves, cv2.MORPH_CLOSE, k11)

    # Remove tiny trunk speckles (sand specks classified as trunk)
    trunk = trunk_raw.astype(np.uint8)
    trunk = cv2.morphologyEx(trunk, cv2.MORPH_OPEN, k3)
    # Shrink trunk away from background edges to reduce misclassification
    trunk = cv2.erode(trunk, k7, iterations=1)

    # ── build output: leaves win over trunk where they overlap ───────────────
    mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
    mask[trunk.astype(bool)]  = 1
    mask[leaves.astype(bool)] = 2
    # Force background over everything
    mask[background] = 0

    return mask


# ─── SAM-based segmentation ──────────────────────────────────────────────────

def _download_sam_checkpoint(ckpt_path: Path) -> None:
    import urllib.request
    url = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
    print(f"Downloading SAM ViT-B checkpoint (~375 MB) → {ckpt_path} ...")
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, ckpt_path)
    print("Download complete.")


def _sam_segment(rgb: np.ndarray, predictor) -> np.ndarray:
    """
    Use SAM automatic mask generation, then colour-classify each segment.

    Strategy:
      - Run SAM to get all segments (no user prompt)
      - For each segment, compute mean HSV → classify as leaves / trunk / bg
    """
    from segment_anything import SamAutomaticMaskGenerator
    import torch

    h, w = rgb.shape[:2]
    mask_generator = SamAutomaticMaskGenerator(
        predictor,
        points_per_side=16,
        pred_iou_thresh=0.88,
        stability_score_thresh=0.92,
        min_mask_region_area=200,
    )

    sam_masks = mask_generator.generate(rgb)   # list of dicts with 'segmentation'

    # Sort largest masks first (background tends to be largest)
    sam_masks.sort(key=lambda m: m["area"], reverse=True)

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    out = np.zeros((h, w), dtype=np.uint8)   # default = background

    for m in sam_masks:
        seg = m["segmentation"]
        if not seg.any():
            continue
        mH = H[seg].mean()
        mS = S[seg].mean()
        mV = V[seg].mean()

        if mH > 90 and mS < 65:          # sky-ish
            label = 0
        elif mS < 50 and mH < 35:        # sand/ground
            label = 0
        elif 25 <= mH <= 82 and mS >= 15: # leaves
            label = 2
        elif mS > 20:                      # saturated non-green → trunk
            label = 1
        else:
            label = 0                      # low-sat → background

        # Paint — later (smaller) masks overwrite earlier (larger) ones
        out[seg] = label

    return out


# ─── visualisation ───────────────────────────────────────────────────────────

def _visualise(rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    overlay = rgb.copy()
    for cls_id, colour in CLASS_COLORS.items():
        m = mask == cls_id
        overlay[m] = (
            np.array(colour) * alpha + rgb[m] * (1 - alpha)
        ).clip(0, 255).astype(np.uint8)
    return overlay


# ─── per-image driver ─────────────────────────────────────────────────────────

def segment_image(
    src: Path,
    dst: Path,
    method: str,
    predictor=None,
) -> np.ndarray:
    img  = Image.open(src).convert("RGB")
    rgb  = np.array(img, dtype=np.uint8)

    if method == "color":
        mask = _colour_segment(rgb)
    elif method == "sam":
        if predictor is None:
            raise RuntimeError("SAM predictor not initialised")
        mask = _sam_segment(rgb, predictor)
    else:
        raise ValueError(f"Unknown method: {method}")

    Image.fromarray(mask, mode="L").save(dst)
    return mask


# ─── main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Generate trunk/leaf/bg semantic masks for UE5 tree images",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--images", required=True,
                    help="Directory containing prepared RGB PNGs (from prepare_ue_data.py)")
    ap.add_argument("--output", required=True,
                    help="Output directory for uint8 mask PNGs")
    ap.add_argument("--method", choices=["color", "sam"], default="color",
                    help="Segmentation method. Default: color")
    ap.add_argument("--sam_ckpt", default=os.path.expanduser("~/.cache/sam/sam_vit_b_01ec64.pth"),
                    help="Path to SAM ViT-B checkpoint (auto-downloaded if missing)")
    ap.add_argument("--visualise", action="store_true",
                    help="Save colourised overlay PNGs alongside masks")
    ap.add_argument("--visualise_n", type=int, default=0,
                    help="If >0, only visualise this many evenly-spaced images (faster)")
    ap.add_argument("--pattern", default="*.png",
                    help="Glob pattern for input images. Default: *.png")
    args = ap.parse_args()

    images_dir = Path(args.images)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    srcs = sorted(images_dir.glob(args.pattern))
    if not srcs:
        print(f"ERROR: no images found in {images_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(srcs)} images  →  method={args.method}")

    # ── SAM setup ────────────────────────────────────────────────────────────
    predictor = None
    if args.method == "sam":
        try:
            from segment_anything import sam_model_registry, SamPredictor
            import torch
        except ImportError:
            print("ERROR: segment-anything not installed.", file=sys.stderr)
            print("  pip install git+https://github.com/facebookresearch/segment-anything.git",
                  file=sys.stderr)
            sys.exit(1)

        ckpt_path = Path(args.sam_ckpt)
        if not ckpt_path.exists():
            _download_sam_checkpoint(ckpt_path)

        device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
        print(f"Loading SAM on {device} ...")
        sam = sam_model_registry["vit_b"](checkpoint=str(ckpt_path))
        sam.to(device)
        predictor = sam  # _sam_segment uses SamAutomaticMaskGenerator internally

    # ── determine which images to visualise ─────────────────────────────────
    vis_dir = output_dir / "visualise"
    if args.visualise:
        vis_dir.mkdir(exist_ok=True)
        n = args.visualise_n if args.visualise_n > 0 else len(srcs)
        step = max(1, len(srcs) // n)
        vis_indices = set(range(0, len(srcs), step))
    else:
        vis_indices = set()

    # ── process ──────────────────────────────────────────────────────────────
    class_pixel_counts = np.zeros(3, dtype=np.int64)

    for i, src in enumerate(srcs):
        dst = output_dir / src.name

        mask = segment_image(src, dst, method=args.method, predictor=predictor)

        for c in range(3):
            class_pixel_counts[c] += (mask == c).sum()

        if i in vis_indices:
            rgb = np.array(Image.open(src).convert("RGB"), dtype=np.uint8)
            vis = _visualise(rgb, mask)
            Image.fromarray(vis).save(vis_dir / src.name)

        if i % 50 == 0 or i == len(srcs) - 1:
            pcts = [f"{CLASS_NAMES[c]}={100*class_pixel_counts[c]/max(1, class_pixel_counts.sum()):.1f}%" for c in range(3)]
            print(f"  [{i+1:3d}/{len(srcs)}]  {src.name}   running avg: {', '.join(pcts)}")

    # ── summary ──────────────────────────────────────────────────────────────
    total = class_pixel_counts.sum()
    print()
    print("=== Mask statistics ===")
    for c in range(3):
        pct = 100 * class_pixel_counts[c] / max(1, total)
        print(f"  Class {c} ({CLASS_NAMES[c]:12s}): {pct:5.1f}% of all pixels")
    print()
    print(f"✓  Masks saved  →  {output_dir}")
    if args.visualise:
        print(f"✓  Overlays     →  {vis_dir}")
    print()
    print("If the segmentation looks wrong, tune thresholds in generate_masks_tree.py")
    print("or re-render with UE 5.4 CustomDepth/Stencil for ground-truth masks.")
    print()
    print("Next step (on RunPod):")
    print("  bash scripts/run_tree01_runpod.sh tree01_prepared")


if __name__ == "__main__":
    main()
