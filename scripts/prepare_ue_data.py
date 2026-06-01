#!/usr/bin/env python3
"""Prepare Unreal Engine 5 rendered images for COLMAP + 3DGS training.

Takes raw UE RGBA PNGs, composites them onto a solid background (so COLMAP
can work without alpha transparency), renames to sequential zero-padded names,
and optionally resizes.

Usage:
    python3 scripts/prepare_ue_data.py \\
        --input  data/tree01 \\
        --output data/tree01_prepared \\
        --width  1920 --height 1080

    # Keep full resolution (slow COLMAP but best quality):
    python3 scripts/prepare_ue_data.py --input data/tree01 --output data/tree01_prepared

    # Subsample every other frame:
    python3 scripts/prepare_ue_data.py --input data/tree01 --output data/tree01_prepared --subsample 2

Output layout:
    <output>/
        images/     <- sequential 0000.png, 0001.png, ... (RGB, white bg)
        manifest.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


# ─── helpers ──────────────────────────────────────────────────────────────────

def composite_rgba(img: Image.Image, bg=(255, 255, 255)) -> Image.Image:
    """Flatten RGBA onto a solid background colour."""
    if img.mode == "RGBA":
        bg_img = Image.new("RGB", img.size, bg)
        bg_img.paste(img, mask=img.split()[3])   # alpha channel as mask
        return bg_img
    return img.convert("RGB")


def process_images(
    input_dir: Path,
    output_dir: Path,
    width: int,
    height: int,
    bg: tuple,
    subsample: int,
    pattern: str,
) -> list:
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    srcs = sorted(input_dir.glob(pattern))
    if not srcs:
        print(f"ERROR: no files matching '{pattern}' found in {input_dir}", file=sys.stderr)
        sys.exit(1)

    if subsample > 1:
        srcs = srcs[::subsample]
        print(f"Subsampled to {len(srcs)} images (every {subsample}th frame)")

    target_size = (width, height) if (width > 0 and height > 0) else None
    if target_size:
        print(f"Resizing to {width}×{height}")
    else:
        print("Keeping original resolution")

    manifest = []
    for idx, src in enumerate(srcs):
        dst_name = f"{idx:04d}.png"
        dst = images_dir / dst_name

        img = Image.open(src)
        original_size = img.size

        img = composite_rgba(img, bg)          # RGBA → RGB

        if target_size and img.size != target_size:
            img = img.resize(target_size, Image.LANCZOS)

        img.save(dst, optimize=False)

        manifest.append({
            "index":         idx,
            "original_name": src.name,
            "prepared_name": dst_name,
            "original_size": list(original_size),
            "output_size":   list(img.size),
        })

        if idx % 50 == 0 or idx == len(srcs) - 1:
            print(f"  [{idx+1:3d}/{len(srcs)}]  {src.name} → {dst_name}  {img.size}")

    return manifest


# ─── main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Prepare UE5 renders for COLMAP + Gaussian Splatting",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--input",  required=True, help="Directory containing UE PNG renders")
    ap.add_argument("--output", required=True, help="Output directory (will be created)")
    ap.add_argument("--width",  type=int, default=1920,
                    help="Output width in pixels (0 = keep original). Default: 1920")
    ap.add_argument("--height", type=int, default=1080,
                    help="Output height in pixels (0 = keep original). Default: 1080")
    ap.add_argument("--bg", nargs=3, type=int, default=[255, 255, 255],
                    metavar=("R", "G", "B"),
                    help="Background colour for transparent pixels. Default: 255 255 255 (white)")
    ap.add_argument("--subsample", type=int, default=1,
                    help="Keep every Nth image. Default: 1 (keep all)")
    ap.add_argument("--pattern", default="*.png",
                    help="Glob pattern to find images. Default: *.png")
    args = ap.parse_args()

    input_dir  = Path(args.input)
    output_dir = Path(args.output)

    if not input_dir.is_dir():
        print(f"ERROR: input directory not found: {input_dir}", file=sys.stderr)
        sys.exit(1)

    print("=" * 60)
    print(f"Input:     {input_dir}")
    print(f"Output:    {output_dir}")
    print(f"Resize:    {args.width}×{args.height} (0=keep original)")
    print(f"Subsample: every {args.subsample}th frame")
    print(f"BG colour: RGB{tuple(args.bg)}")
    print("=" * 60)

    manifest = process_images(
        input_dir=input_dir,
        output_dir=output_dir,
        width=args.width,
        height=args.height,
        bg=tuple(args.bg),
        subsample=args.subsample,
        pattern=args.pattern,
    )

    # Save manifest (used by generate_masks_tree.py to know the ordering)
    manifest_path = output_dir / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(
            {
                "source":    str(input_dir),
                "count":     len(manifest),
                "subsample": args.subsample,
                "bg_colour": args.bg,
                "images":    manifest,
            },
            f, indent=2,
        )

    print()
    print(f"✓  Prepared {len(manifest)} images  →  {output_dir / 'images'}")
    print(f"✓  Manifest                        →  {manifest_path}")
    print()
    print("Next steps:")
    print(f"  1. Generate semantic masks:")
    print(f"     python3 scripts/generate_masks_tree.py \\")
    print(f"         --images {output_dir}/images \\")
    print(f"         --output {output_dir}/masks")
    print()
    print(f"  2. Sync to RunPod:")
    print(f"     bash sync_to_runpod.sh --with-data {output_dir.name}")
    print()
    print(f"  3. On RunPod, run COLMAP + 3DGS:")
    print(f"     bash scripts/run_tree01_runpod.sh {output_dir.name}")


if __name__ == "__main__":
    main()
