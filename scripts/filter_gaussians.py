#!/usr/bin/env python3
"""Filter stray/floater Gaussians from a trained 3DGS model.

Removes stray Gaussians far from the main structure by cropping to a
bounding box around the densest region. Preserves all Gaussians inside
the box regardless of opacity (so thin leaves/branches are kept).

Filter modes:
  - Auto bbox (default): detect dense tree core, crop to percentile box + padding
  - Manual bbox: user-specified bounding box crop
  - Legacy: opacity/scale/KNN (optional, off by default)

Usage:
    # Auto crop to densest region (recommended):
    python3 scripts/filter_gaussians.py \\
        --ply  outputs/tree01/model/point_cloud/iteration_30000/point_cloud.ply \\
        --output outputs/tree01/filtered_point_cloud.ply \\
        --auto_bbox

    # Auto bbox with custom percentile and padding:
    python3 scripts/filter_gaussians.py \\
        --ply ... --output ... \\
        --auto_bbox --percentile_lo 3 --percentile_hi 97 --padding 2.0

    # Manual bounding box crop:
    python3 scripts/filter_gaussians.py \\
        --ply ... --output ... \\
        --bbox -5,60,-10,15,-5,10

    # Legacy opacity/scale filter (not recommended for trees):
    python3 scripts/filter_gaussians.py \\
        --ply ... --output ... \\
        --opacity_min 0.15 --scale_max 0.2 \\
        --knn_neighbors 30 --knn_std_ratio 1.5
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def compute_auto_bbox(xyz, opacity, percentile_lo=5, percentile_hi=95, padding=2.0,
                      density_weight=True):
    """Compute a bounding box around the densest region of the point cloud.

    Uses high-opacity points (>0.5) to find the tree core via density
    clustering, computes percentile bounds on the MAIN cluster, and adds
    padding. This avoids ground-plane scatter stretching the box.

    Returns (bbox_6tuple, center, info_dict).
    """
    from scipy.spatial import cKDTree

    # Use high-opacity points to detect the tree core
    core_mask = opacity > 0.5
    if core_mask.sum() < 100:
        thresh = np.median(opacity)
        core_mask = opacity >= thresh

    core_pts = xyz[core_mask]
    core_opac = opacity[core_mask]

    # ── Find the main dense cluster ──────────────────────────────
    # Estimate density: count neighbours within a radius for each point.
    # This filters out ground-plane scatter that inflates the bbox.
    tree = cKDTree(core_pts)

    # Adaptive radius: use 10th percentile of 10-NN distances
    sample_n = min(5000, len(core_pts))
    sample_idx = np.random.default_rng(42).choice(len(core_pts), sample_n, replace=False)
    dists_sample, _ = tree.query(core_pts[sample_idx], k=11)
    radius = float(np.percentile(dists_sample[:, -1], 30))
    print(f"      Density radius: {radius:.3f}")

    # Count neighbours for all points
    counts = tree.query_ball_point(core_pts, r=radius, return_length=True)
    density_thresh = np.percentile(counts, 25)  # keep top 75% by density

    dense_mask = counts >= density_thresh
    dense_pts = core_pts[dense_mask]
    dense_opac = core_opac[dense_mask]
    print(f"      Dense core: {len(dense_pts):,} / {len(core_pts):,} high-opacity points")

    if len(dense_pts) < 50:
        # Fallback to all core points
        dense_pts = core_pts
        dense_opac = core_opac

    if density_weight:
        weights = dense_opac
        center = np.average(dense_pts, weights=weights, axis=0)
    else:
        center = dense_pts.mean(axis=0)

    # Percentile bounds on the dense cluster only
    lo = np.percentile(dense_pts, percentile_lo, axis=0)
    hi = np.percentile(dense_pts, percentile_hi, axis=0)

    # Add padding
    bbox = [
        float(lo[0] - padding), float(hi[0] + padding),
        float(lo[1] - padding), float(hi[1] + padding),
        float(lo[2] - padding), float(hi[2] + padding),
    ]

    info = {
        "center": center.tolist(),
        "core_points": int(core_mask.sum()),
        "dense_points": int(len(dense_pts)),
        "density_radius": radius,
        "percentile_lo": percentile_lo,
        "percentile_hi": percentile_hi,
        "padding": padding,
        "bbox_raw": [lo.tolist(), hi.tolist()],
    }

    return bbox, center, info


def connected_component_filter(xyz, mask, radius=0.08, min_component_size=500):
    """Prune floater islands by keeping only the largest connected component
    (plus any other components above `min_component_size`).

    Builds an undirected graph where two points are connected if they are
    within `radius` of each other, runs SciPy's `connected_components`, and
    keeps the largest component + any other big-enough ones. Isolated
    floaters end up in tiny components and get pruned without depending on
    opacity (so thin leaves/twigs are preserved as long as they are part of
    the tree's connectivity).

    Returns (new_mask, stats_dict).
    """
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    indices = np.where(mask)[0]
    pts = xyz[indices]
    if len(pts) == 0:
        return mask, {"cc_removed": 0, "cc_components": 0, "cc_largest": 0}

    tree = cKDTree(pts)
    pairs = tree.query_pairs(r=radius, output_type="ndarray")

    if len(pairs) == 0:
        # No connections at all — everything is its own component
        return mask, {
            "cc_removed": int(len(pts)),
            "cc_components": int(len(pts)),
            "cc_largest": 1,
        }

    row  = np.concatenate([pairs[:, 0], pairs[:, 1]])
    col  = np.concatenate([pairs[:, 1], pairs[:, 0]])
    data = np.ones(len(row), dtype=np.uint8)
    graph = coo_matrix((data, (row, col)), shape=(len(pts), len(pts))).tocsr()

    n_comp, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels)
    largest = int(sizes.argmax())

    # Keep the largest plus any other components above min_component_size
    keep_local = (labels == largest) | (sizes[labels] >= min_component_size)

    new_mask = mask.copy()
    new_mask[indices[~keep_local]] = False

    return new_mask, {
        "cc_removed":    int((~keep_local).sum()),
        "cc_components": int(n_comp),
        "cc_largest":    int(sizes[largest]),
        "cc_radius":     float(radius),
        "cc_min_size":   int(min_component_size),
    }


def filter_gaussians(
    ply_path: str,
    output_path: str,
    auto_bbox: bool = False,
    percentile_lo: float = 5,
    percentile_hi: float = 95,
    padding: float = 2.0,
    bbox: list = None,
    opacity_min: float = None,
    scale_max: float = None,
    knn_neighbors: int = 20,
    knn_std_ratio: float = 2.0,
    skip_outlier: bool = False,
    cc_filter: bool = True,
    cc_radius: float = 0.02,
    cc_min_component_size: int = 3000,
) -> dict:
    """Filter a gaussian-splatting PLY and write the filtered result.

    Primary mode: auto_bbox crops to the dense tree core.
    Legacy mode: opacity_min / scale_max thresholds (off by default).

    Returns a dict with stats about the filtering.
    """
    from plyfile import PlyData, PlyElement

    t0 = time.time()

    # ── Load ─────────────────────────────────────────────────────
    print(f"Loading {ply_path} ...")
    plydata = PlyData.read(ply_path)
    vertex = plydata["vertex"]
    n_original = len(vertex.data)
    print(f"  {n_original:,} Gaussians, {len(vertex.properties)} properties")

    # Extract arrays for filtering
    xyz = np.column_stack([vertex["x"], vertex["y"], vertex["z"]])
    opacity_raw = vertex["opacity"]
    opacity = sigmoid(opacity_raw)
    scales = np.column_stack([vertex["scale_0"], vertex["scale_1"], vertex["scale_2"]])
    max_scale = np.exp(scales).max(axis=1)

    # Start with all-True mask
    mask = np.ones(n_original, dtype=bool)
    stats = {"original": n_original, "mode": "auto_bbox" if auto_bbox else "manual"}

    step_num = 0

    # ── 1. Auto bounding box (density-based) ─────────────────────
    if auto_bbox:
        step_num += 1
        print(f"  [{step_num}] Computing density-based bounding box ...")
        print(f"      Percentiles: {percentile_lo}-{percentile_hi}, padding: {padding}")

        bbox, center, bbox_info = compute_auto_bbox(
            xyz, opacity,
            percentile_lo=percentile_lo,
            percentile_hi=percentile_hi,
            padding=padding,
        )
        stats["auto_bbox_info"] = bbox_info

        x_min, x_max, y_min, y_max, z_min, z_max = bbox
        bbox_mask = (
            (xyz[:, 0] >= x_min) & (xyz[:, 0] <= x_max) &
            (xyz[:, 1] >= y_min) & (xyz[:, 1] <= y_max) &
            (xyz[:, 2] >= z_min) & (xyz[:, 2] <= z_max)
        )
        n_bbox_removed = (~bbox_mask & mask).sum()
        mask &= bbox_mask
        print(f"      Center: [{center[0]:.1f}, {center[1]:.1f}, {center[2]:.1f}]")
        print(f"      Box: X[{x_min:.1f},{x_max:.1f}] Y[{y_min:.1f},{y_max:.1f}] Z[{z_min:.1f},{z_max:.1f}]")
        print(f"      Removed {n_bbox_removed:,} (outside box), remaining {mask.sum():,}")
        stats["bbox"] = [x_min, x_max, y_min, y_max, z_min, z_max]
        stats["bbox_removed"] = int(n_bbox_removed)

    # ── 2. Manual bounding box crop ──────────────────────────────
    elif bbox is not None and len(bbox) == 6:
        step_num += 1
        x_min, x_max, y_min, y_max, z_min, z_max = bbox
        bbox_mask = (
            (xyz[:, 0] >= x_min) & (xyz[:, 0] <= x_max) &
            (xyz[:, 1] >= y_min) & (xyz[:, 1] <= y_max) &
            (xyz[:, 2] >= z_min) & (xyz[:, 2] <= z_max)
        )
        n_bbox_removed = (~bbox_mask & mask).sum()
        mask &= bbox_mask
        print(f"  [{step_num}] Bbox [{x_min},{x_max}]x[{y_min},{y_max}]x[{z_min},{z_max}]: "
              f"removed {n_bbox_removed:,}, remaining {mask.sum():,}")
        stats["bbox"] = [x_min, x_max, y_min, y_max, z_min, z_max]
        stats["bbox_removed"] = int(n_bbox_removed)

    # ── 3. Opacity filter (optional, legacy) ─────────────────────
    if opacity_min is not None:
        step_num += 1
        opacity_mask = opacity >= opacity_min
        n_opacity_removed = (~opacity_mask & mask).sum()
        mask &= opacity_mask
        print(f"  [{step_num}] Opacity >= {opacity_min}: removed {n_opacity_removed:,}, remaining {mask.sum():,}")
        stats["opacity_removed"] = int(n_opacity_removed)

    # ── 4. Scale filter (optional, legacy) ───────────────────────
    if scale_max is not None:
        step_num += 1
        scale_mask = max_scale <= scale_max
        n_scale_removed = (~scale_mask & mask).sum()
        mask &= scale_mask
        print(f"  [{step_num}] Scale <= {scale_max}: removed {n_scale_removed:,}, remaining {mask.sum():,}")
        stats["scale_removed"] = int(n_scale_removed)

    # ── 5. KNN statistical outlier removal (optional) ────────────
    if not skip_outlier and mask.sum() > knn_neighbors:
        step_num += 1
        print(f"  [{step_num}] KNN outlier removal (k={knn_neighbors}, std={knn_std_ratio}) ...")
        from scipy.spatial import cKDTree

        pts = xyz[mask]
        tree = cKDTree(pts)
        dists, _ = tree.query(pts, k=knn_neighbors + 1)
        mean_dists = dists[:, 1:].mean(axis=1)  # skip self

        global_mean = mean_dists.mean()
        global_std = mean_dists.std()
        threshold = global_mean + knn_std_ratio * global_std

        inlier_local = mean_dists < threshold
        n_knn_removed = (~inlier_local).sum()

        # Map back to global mask
        indices = np.where(mask)[0]
        mask[indices[~inlier_local]] = False

        print(f"      threshold: {threshold:.4f} (mean={global_mean:.4f}, std={global_std:.4f})")
        print(f"      removed {n_knn_removed:,}, remaining {mask.sum():,}")
        stats["knn_removed"] = int(n_knn_removed)
    elif skip_outlier:
        print(f"  [~] KNN outlier removal: skipped")

    # ── 6. Connected-component floater pruning ───────────────────
    if cc_filter and mask.sum() > 0:
        step_num += 1
        print(f"  [{step_num}] Connected-component floater pruning "
              f"(radius={cc_radius}, min_size={cc_min_component_size}) ...")
        mask, cc_stats = connected_component_filter(
            xyz, mask,
            radius=cc_radius,
            min_component_size=cc_min_component_size,
        )
        print(f"      components: {cc_stats['cc_components']:,}, "
              f"largest: {cc_stats['cc_largest']:,}, "
              f"removed: {cc_stats['cc_removed']:,}, "
              f"remaining {mask.sum():,}")
        stats.update(cc_stats)
    elif not cc_filter:
        print(f"  [~] Connected-component pruning: skipped")

    # ── Write filtered PLY ───────────────────────────────────────
    n_filtered = int(mask.sum())
    stats["filtered"] = n_filtered
    stats["removed_total"] = n_original - n_filtered
    stats["removed_pct"] = round((1 - n_filtered / n_original) * 100, 1)

    filtered_data = vertex.data[mask]
    el = PlyElement.describe(filtered_data, "vertex")
    PlyData([el], text=False, byte_order="<").write(output_path)

    elapsed = time.time() - t0
    stats["elapsed_s"] = round(elapsed, 1)

    print(f"\n{'='*50}")
    print(f"  Input:    {n_original:,} Gaussians")
    print(f"  Output:   {n_filtered:,} Gaussians ({stats['removed_pct']}% removed)")
    print(f"  Saved to: {output_path}")
    print(f"  Time:     {elapsed:.1f}s")
    print(f"{'='*50}")

    return stats


def main():
    ap = argparse.ArgumentParser(
        description="Filter stray Gaussians from a trained 3DGS model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--ply", required=True, help="Input gaussian-splatting PLY")
    ap.add_argument("--output", required=True, help="Output filtered PLY")

    # Auto bbox mode (recommended)
    ap.add_argument("--auto_bbox", action="store_true",
                    help="Auto-detect bounding box around densest region (recommended)")
    ap.add_argument("--percentile_lo", type=float, default=5,
                    help="Lower percentile for auto bbox (default: 5)")
    ap.add_argument("--percentile_hi", type=float, default=95,
                    help="Upper percentile for auto bbox (default: 95)")
    ap.add_argument("--padding", type=float, default=2.0,
                    help="Padding around auto bbox in scene units (default: 2.0)")

    # Manual bbox
    ap.add_argument("--bbox", type=str, default=None,
                    help="Manual bounding box: x_min,x_max,y_min,y_max,z_min,z_max")

    # Legacy filters (off by default)
    ap.add_argument("--opacity_min", type=float, default=None,
                    help="Min sigmoid opacity to keep (off by default)")
    ap.add_argument("--scale_max", type=float, default=None,
                    help="Max Gaussian scale to keep (off by default)")
    ap.add_argument("--knn_neighbors", type=int, default=20,
                    help="KNN neighbours for outlier removal (default: 20)")
    ap.add_argument("--knn_std_ratio", type=float, default=2.0,
                    help="Std ratio for outlier removal (default: 2.0)")
    ap.add_argument("--no_outlier", action="store_true", default=True,
                    help="Skip KNN outlier removal (default: skip)")
    ap.add_argument("--with_outlier", action="store_true",
                    help="Enable KNN outlier removal")

    # Connected-component floater pruning (on by default)
    ap.add_argument("--cc_radius", type=float, default=0.02,
                    help="Connection radius for CC graph (scene units). "
                         "Two points are linked if within this distance. "
                         "Tuned default: 0.02 (matches typical Gaussian spacing "
                         "of filtered 3DGS clouds; was 0.08 — too loose, billions of pairs).")
    ap.add_argument("--cc_min_component_size", type=int, default=3000,
                    help="Components below this size are pruned (largest "
                         "component is always kept). Tuned default: 3000 "
                         "(kills floater islands; was 500 — too permissive).")
    ap.add_argument("--no_cc", action="store_true",
                    help="Disable connected-component floater pruning")

    ap.add_argument("--report", type=str, default=None,
                    help="Write JSON stats report to this path")
    args = ap.parse_args()

    bbox = None
    if args.bbox:
        bbox = [float(x) for x in args.bbox.split(",")]
        if len(bbox) != 6:
            print("ERROR: bbox must have 6 values: x_min,x_max,y_min,y_max,z_min,z_max",
                  file=sys.stderr)
            sys.exit(1)

    # --with_outlier overrides --no_outlier
    skip_outlier = not args.with_outlier

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    stats = filter_gaussians(
        ply_path=args.ply,
        output_path=args.output,
        auto_bbox=args.auto_bbox,
        percentile_lo=args.percentile_lo,
        percentile_hi=args.percentile_hi,
        padding=args.padding,
        bbox=bbox,
        opacity_min=args.opacity_min,
        scale_max=args.scale_max,
        knn_neighbors=args.knn_neighbors,
        knn_std_ratio=args.knn_std_ratio,
        skip_outlier=skip_outlier,
        cc_filter=not args.no_cc,
        cc_radius=args.cc_radius,
        cc_min_component_size=args.cc_min_component_size,
    )

    if args.report:
        with open(args.report, "w") as f:
            json.dump(stats, f, indent=2)
        print(f"  Report:   {args.report}")


if __name__ == "__main__":
    main()
