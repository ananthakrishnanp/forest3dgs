#!/usr/bin/env python3
"""Semantic label lifting for a single UE5 tree — 3 classes.

Loads the trained gaussian-splatting PLY, loads COLMAP cameras,
reads the uint8 semantic masks, runs multi-view voting label lifting
with depth-based occlusion testing, exports a labelled PLY, and
evaluates if GT masks are provided.

Classes:
    0 = background  (sky, ground, sand)
    1 = trunk       (bark, branches)
    2 = leaves      (foliage, canopy)

Usage:
    python3 scripts/lift_tree01.py \\
        --ply        /workspace/outputs/tree01/model/point_cloud/iteration_30000/point_cloud.ply \\
        --colmap_dir /workspace/data/tree01_prepared/sparse/0/txt \\
        --masks_dir  /workspace/data/tree01_prepared/masks \\
        --images_dir /workspace/data/tree01_prepared/images \\
        --output_dir /workspace/outputs/tree01 \\
        --device     cuda
"""

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

# ── Make sure forest_3dgs src is importable (works on RunPod after sync) ─────
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# ── Class definitions for tree01 ──────────────────────────────────────────────
CLASS_NAMES  = {0: "background", 1: "trunk", 2: "leaves"}
CLASS_COLORS_VIS = {   # for saving colourised PLY
    0: (100, 100, 100),
    1: (139,  90,  43),
    2: ( 60, 140,  60),
}
N_CLASSES = 3


# ── UE greyscale mask conversion ────────────────────────────────────────────

_MASK_THRESHOLDS = None  # set once by detect_mask_thresholds()


def detect_mask_thresholds(masks_dir: Path, sample_n: int = 5):
    """Inspect a few masks, find the dominant non-zero pixel values, and
    derive midpoint thresholds. Stores result in module-global so subsequent
    convert_ue_mask_to_labels() calls use the right scheme.

    Handles both:
      pre-tonemap-fix renders : 0=sky, 155=ground, 212=wood, 255=foliage
      post-tonemap-fix renders: 0=sky, 204=ground, 235=wood, 255=foliage
                                (UE filmic curve compresses bright values)
    """
    global _MASK_THRESHOLDS
    files = sorted(masks_dir.glob("*.png"))[:sample_n]
    if not files:
        _MASK_THRESHOLDS = (184, 234)  # legacy default
        return _MASK_THRESHOLDS

    # Aggregate histogram across sample
    agg = np.zeros(256, dtype=np.int64)
    for fn in files:
        raw = np.array(Image.open(fn))
        if raw.ndim == 3:
            raw = raw[:, :, 0]
        agg += np.bincount(raw.ravel(), minlength=256)

    total = agg.sum()
    # Peaks = bins with >0.5% of pixels, excluding 0 (sky) and merging adjacent
    # dithered values within ±2 of each other.
    peaks = []
    for v in range(1, 256):
        if agg[v] > total * 0.005:
            if peaks and v - peaks[-1] <= 2:
                continue
            peaks.append(v)

    if len(peaks) >= 3:
        ground_v, wood_v, foliage_v = peaks[0], peaks[1], peaks[-1]
        wood_min    = (ground_v + wood_v) // 2
        foliage_min = (wood_v + foliage_v) // 2
        print(f"[mask] detected scheme: ground={ground_v}, wood={wood_v}, foliage={foliage_v}  "
              f"→ thresholds wood_min={wood_min}, foliage_min={foliage_min}")
        _MASK_THRESHOLDS = (wood_min, foliage_min)
    elif len(peaks) == 2:
        wood_v, foliage_v = peaks
        foliage_min = (wood_v + foliage_v) // 2
        print(f"[mask] detected 2 fg peaks: wood={wood_v}, foliage={foliage_v}  "
              f"→ thresholds wood_min={wood_v}, foliage_min={foliage_min}")
        _MASK_THRESHOLDS = (wood_v, foliage_min)
    else:
        print(f"[mask] only {len(peaks)} non-bg peak(s) found — falling back to legacy thresholds")
        _MASK_THRESHOLDS = (184, 234)
    return _MASK_THRESHOLDS


def convert_ue_mask_to_labels(grey: np.ndarray) -> np.ndarray:
    """Convert UE material-swapped greyscale mask to label IDs (0/1/2).

    Uses thresholds set by detect_mask_thresholds() — call that ONCE before
    looping over masks. Falls back to the legacy pre-tonemap-fix thresholds
    (184/234) if auto-detection wasn't run.
    """
    if _MASK_THRESHOLDS is None:
        wood_min, foliage_min = 184, 234   # legacy default
    else:
        wood_min, foliage_min = _MASK_THRESHOLDS
    label = np.zeros_like(grey, dtype=np.uint8)
    label[(grey >= wood_min) & (grey < foliage_min)] = 1   # trunk
    label[grey >= foliage_min] = 2                          # foliage
    return label


def load_mask_auto(path: Path) -> np.ndarray:
    """Load a mask PNG and auto-detect format.

    If max pixel value > 3, it's a UE greyscale mask -> convert to labels.
    Otherwise it's already a label map (0/1/2) and is returned as-is.
    """
    raw = np.array(Image.open(path))
    # Handle RGBA (UE outputs RGBA with full alpha)
    if raw.ndim == 3:
        raw = raw[:, :, 0]   # R=G=B for greyscale
    if raw.max() > 3:
        return convert_ue_mask_to_labels(raw)
    return raw.astype(np.uint8)


# ═══════════════════════════════════════════════════════════════════════════════
# PLY loader (reads gaussian-splatting format directly — no torch required)
# ═══════════════════════════════════════════════════════════════════════════════

def _parse_ply_header(f):
    """Return (property_names, data_start_byte, n_vertices)."""
    props = []
    n_verts = 0
    while True:
        line = f.readline().decode("ascii").strip()
        if line.startswith("element vertex"):
            n_verts = int(line.split()[-1])
        elif line.startswith("property float"):
            props.append(line.split()[-1])
        elif line == "end_header":
            break
    return props, f.tell(), n_verts


def load_gaussians_from_ply(ply_path: Path) -> dict:
    """Load gaussian-splatting binary PLY -> dict of numpy arrays.

    Returns at minimum:
        xyz        (N,3)  float32
        opacity    (N,)   float32  (raw, before sigmoid)
        f_dc       (N,3)  float32  (DC SH coefficients)
        scales     (N,3)  float32  (log scales)
    """
    print(f"Loading PLY: {ply_path}")
    with open(ply_path, "rb") as f:
        props, data_start, n_verts = _parse_ply_header(f)
        f.seek(data_start)
        n_props = len(props)
        raw = np.frombuffer(f.read(n_verts * n_props * 4), dtype=np.float32)
    raw = raw.reshape(n_verts, n_props)

    prop_idx = {p: i for i, p in enumerate(props)}
    out = {"n": n_verts, "prop_names": props}

    # Position
    out["xyz"] = raw[:, [prop_idx["x"], prop_idx["y"], prop_idx["z"]]]

    # Opacity (raw logit — sigmoid gives actual opacity)
    if "opacity" in prop_idx:
        out["opacity"] = raw[:, prop_idx["opacity"]]
    else:
        out["opacity"] = np.zeros(n_verts, dtype=np.float32)

    # DC colour SH coefficients
    dc_keys = ["f_dc_0", "f_dc_1", "f_dc_2"]
    if all(k in prop_idx for k in dc_keys):
        out["f_dc"] = raw[:, [prop_idx[k] for k in dc_keys]]

    # Scales (for Gaussian radius estimation in depth test)
    scale_keys = ["scale_0", "scale_1", "scale_2"]
    if all(k in prop_idx for k in scale_keys):
        out["scales"] = raw[:, [prop_idx[k] for k in scale_keys]]

    print(f"  {n_verts:,} Gaussians loaded, {len(props)} properties each")
    return out


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x.clip(-80, 80)))


def sh_dc_to_rgb(f_dc: np.ndarray) -> np.ndarray:
    """Convert DC SH coefficient to RGB in [0,1]."""
    C0 = 0.28209479177387814
    return (f_dc * C0 + 0.5).clip(0, 1)


# ═══════════════════════════════════════════════════════════════════════════════
# COLMAP camera loader (reads TXT format produced by run_colmap.sh)
# ═══════════════════════════════════════════════════════════════════════════════

def load_colmap_txt(colmap_dir: Path):
    """Load cameras.txt + images.txt -> list of camera dicts.

    Each dict has:
        name   str          image filename (e.g. "0042.png")
        K      (3,3) float  intrinsic matrix
        R      (3,3) float  rotation    world->camera
        t      (3,)  float  translation world->camera
        w, h   int          image dimensions
    """
    cameras_file = colmap_dir / "cameras.txt"
    images_file  = colmap_dir / "images.txt"

    if not cameras_file.exists() or not images_file.exists():
        raise FileNotFoundError(
            f"COLMAP TXT files not found in {colmap_dir}\n"
            "Run run_colmap.sh first."
        )

    # ── Parse cameras.txt ────────────────────────────────────────────────────
    cam_data = {}
    with open(cameras_file) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            cam_id = int(parts[0])
            model  = parts[1]
            w, h   = int(parts[2]), int(parts[3])
            params = list(map(float, parts[4:]))
            if model in ("OPENCV", "FULL_OPENCV"):
                fx, fy, cx, cy = params[:4]
            elif model == "PINHOLE":
                fx, fy, cx, cy = params[:4]
            elif model == "SIMPLE_PINHOLE":
                fx = fy = params[0]; cx, cy = params[1], params[2]
            elif model == "SIMPLE_RADIAL":
                fx = fy = params[0]; cx, cy = params[1], params[2]
            else:
                fx = fy = params[0]; cx, cy = params[1], params[2]
            K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
            cam_data[cam_id] = {"K": K, "w": w, "h": h}

    # ── Parse images.txt ─────────────────────────────────────────────────────
    cameras = []
    with open(images_file) as f:
        # IMPORTANT: keep blank lines — they're the POINTS2D[] placeholders
        # for cameras with no 2D observations (which is the case for poses
        # exported directly from a renderer). Stripping them collapses the
        # 2-line-per-camera structure and causes every other camera to be
        # silently skipped.
        lines = [l.rstrip() for l in f if not l.lstrip().startswith("#")]

    i = 0
    while i < len(lines):
        parts = lines[i].split()
        if len(parts) < 9:
            i += 1
            continue
        qw, qx, qy, qz = map(float, parts[1:5])
        tx, ty, tz      = map(float, parts[5:8])
        cam_id          = int(parts[8])
        name            = parts[9]
        i += 2   # skip the point-observation line

        # Filter out junk paths COLMAP can pick up from autosaves/caches.
        # Notably .ipynb_checkpoints/ directories that Jupyter creates next
        # to image folders — those aren't real camera shots.
        if ".ipynb_checkpoints" in name or name.startswith(".") or "__pycache__" in name:
            continue

        R = _quat_to_rot(qw, qx, qy, qz)
        t = np.array([tx, ty, tz], dtype=np.float64)

        cd = cam_data.get(cam_id, cam_data.get(1, {}))
        cameras.append({
            "name": name,
            "K":    cd.get("K", np.eye(3)),
            "R":    R,
            "t":    t,
            "w":    cd.get("w", 1920),
            "h":    cd.get("h", 1080),
        })

    print(f"Loaded {len(cameras)} COLMAP cameras from {colmap_dir}")
    return cameras


def _quat_to_rot(qw, qx, qy, qz) -> np.ndarray:
    """Normalised quaternion -> 3x3 rotation matrix."""
    n = (qw**2 + qx**2 + qy**2 + qz**2) ** 0.5
    if n < 1e-9:
        return np.eye(3)
    qw, qx, qy, qz = qw/n, qx/n, qy/n, qz/n
    return np.array([
        [1 - 2*(qy**2 + qz**2),   2*(qx*qy - qz*qw),   2*(qx*qz + qy*qw)],
        [    2*(qx*qy + qz*qw), 1 - 2*(qx**2 + qz**2),  2*(qy*qz - qx*qw)],
        [    2*(qx*qz - qy*qw),   2*(qy*qz + qx*qw), 1 - 2*(qx**2 + qy**2)],
    ], dtype=np.float64)


# ═══════════════════════════════════════════════════════════════════════════════
# Per-Gaussian geometric shape descriptors (PCA over k-NN neighbourhood)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_geometric_features(xyz: np.ndarray, k: int = 20) -> tuple:
    """Local-shape descriptors from PCA of the k-NN covariance.

    For each point, gather its k nearest neighbours, compute the 3×3
    covariance, get eigenvalues λ1 ≥ λ2 ≥ λ3. Classical Demantké/Weinmann
    dimensionality features:

        linearity   = (λ1 − λ2) / λ1   high for 1D structures (branches, trunk)
        planarity   = (λ2 − λ3) / λ1   high for 2D surfaces (flat leaf blades)
        scattering  =  λ3      / λ1   high for 3D scatter (chaotic foliage volume)
        verticality = |ẑ · ê(λ1)|       z-component of the dominant eigvec
                                       (= branch axis for linear points)

    Returns four (N,) float32 arrays in active-Gaussian order.
    """
    from scipy.spatial import cKDTree
    N = len(xyz)
    print(f"  Computing PCA shape features (k={k}) over {N:,} points ...")
    t0 = time.time()
    tree = cKDTree(xyz)
    # k+1 because the point's own row appears as its nearest neighbour
    _, nbrs = tree.query(xyz, k=k + 1)
    nbrs = nbrs[:, 1:]  # drop self
    # Gather (N, k, 3) and centre
    nbr_xyz   = xyz[nbrs]
    centroids = nbr_xyz.mean(axis=1, keepdims=True)
    deltas    = nbr_xyz - centroids
    # Vectorised covariance: (N, 3, 3)
    cov = np.einsum('nki,nkj->nij', deltas, deltas) / float(k)
    # eigh returns ascending eigvals; eigvecs columns correspond to eigvals
    eigvals, eigvecs = np.linalg.eigh(cov)
    l3 = eigvals[:, 0]
    l2 = eigvals[:, 1]
    l1 = eigvals[:, 2]
    safe_l1 = np.maximum(l1, 1e-12)
    linearity   = ((l1 - l2) / safe_l1).astype(np.float32)
    planarity   = ((l2 - l3) / safe_l1).astype(np.float32)
    scattering  = (l3 / safe_l1).astype(np.float32)
    # Dominant eigvec = eigvecs[:, :, 2] (column for largest eigval)
    dominant_vec = eigvecs[:, :, 2]
    verticality  = np.abs(dominant_vec[:, 2]).astype(np.float32)
    print(f"  Shape features computed in {time.time() - t0:.1f}s "
          f"(median linearity={np.median(linearity):.3f}, "
          f"scattering={np.median(scattering):.3f})")
    return linearity, planarity, scattering, verticality


# ═══════════════════════════════════════════════════════════════════════════════
# Label lifting (multi-view voting with depth-based occlusion)
# ═══════════════════════════════════════════════════════════════════════════════

def _build_depth_buffer(pts_c, ui, vi, w, h):
    """Build a per-pixel min-depth buffer from projected Gaussians.

    Used to reject occluded Gaussians: if a Gaussian's depth is much
    greater than the nearest depth at that pixel, its vote is discarded.
    """
    depth_buf = np.full((h, w), np.inf, dtype=np.float64)
    depths = pts_c[:, 2]
    flat_idx = vi * w + ui
    np.minimum.at(depth_buf.ravel(), flat_idx, depths)
    return depth_buf


def lift_labels(
    xyz:       np.ndarray,       # (N,3) Gaussian centres
    cameras:   list,             # list of camera dicts
    masks_dir: Path,             # directory of uint8 mask PNGs
    n_classes: int = N_CLASSES,
    opacity:   np.ndarray = None,
    scales:    np.ndarray = None,
    rgb:       np.ndarray = None,  # (N,3) float [0,1] from SH DC; used for prior tiebreaker
    opacity_thresh: float = 0.003,
    depth_margin: float = 8.0,
    depth_patch_radius: int = 1,
    mask_dilate: int = 0,
    dilate_priority: str = "trunk",
    vote_kernel: int = 3,
    vote_only_fg: bool = True,
    min_votes:   int = 1,
    min_fg_seen: int = 2,
    min_fg_ratio: float = 0.20,
    ground_lock_views: int = 2,
    knn_smooth:  int = 8,
    knn_radius:  float = 0.015,
    class_aware_knn: bool = True,
    rgb_prior: bool = True,
    # Per-active-Gaussian shape features (M-sized arrays); pass to enable
    # geometric prior + branch-rescue + ground-unlock heuristics.
    linearity:   np.ndarray = None,
    planarity:   np.ndarray = None,
    scattering:  np.ndarray = None,
    verticality: np.ndarray = None,
    geom_prior: bool = True,
    geom_linear_thresh: float = 0.6,
    geom_scatter_thresh: float = 0.35,
    geom_plane_thresh: float = 0.55,
    geom_rescue_linear: float = 0.7,
    save_diagnostics: bool = True,
) -> tuple:
    """Multi-view voting with depth-based occlusion testing — improved pipeline.

    Key changes from the original:

    1. **Tree-membership separated from tree-class**: low/no-evidence Gaussians
       are marked UNMAPPED, not background. Background votes are tracked only
       as visibility diagnostics (when `vote_only_fg=True`), so the only way
       a Gaussian ends up bg is by remaining unmapped after kNN propagation.

    2. **Patch-based depth test** (`depth_patch_radius=r`): the nearest-depth
       reference is the min over a (2r+1)² window instead of a single pixel.
       Fills sparse single-pixel-min holes for thin structures like branches.

    3. **Class-aware kNN propagation** (`class_aware_knn=True`): trunk seeds
       propagate at a tighter radius than leaf seeds, and never let leaves
       overwrite confidently-voted trunk.

    4. **RGB prior tiebreaker** (`rgb_prior=True`): on ambiguous trunk/leaf
       votes, the SH DC RGB tilts the decision (greenish → leaves, brownish
       → trunk).

    5. **Diagnostics** (`save_diagnostics=True`): per-Gaussian counters for
       seen / depth_pass / fg_seen, plus a histogram printed and returned
       so you can see WHERE points are getting lost.

    Args:
        depth_margin: tolerance multiplier for occlusion test (in units of
            max-Gaussian-radius). Higher = more lenient.
        depth_patch_radius: r for the (2r+1)² depth-buffer patch min. 0
            reverts to single-pixel min (original).
        mask_dilate: pixels to dilate non-background mask regions before
            voting. Compensates for sub-pixel pose drift.
        dilate_priority: at overlap between dilated trunk and dilated leaves,
            "leaves" wins (leaves overwrite trunk) or "trunk" wins.
        vote_kernel: side-length (odd) of voting patch.
        vote_only_fg: if True, bg mask pixels do NOT cast class votes (they
            only contribute to seen/depth_pass diagnostics).
        min_votes: minimum total votes to keep a label; below → unmapped.
        knn_smooth: k for unmapped-point propagation. 0 disables.
        knn_radius: hard max distance for kNN propagation (scene units).
            0 = unlimited (not recommended).
        class_aware_knn: propagate trunk and leaves in separate passes.
        rgb_prior: tiebreak ambiguous trunk-vs-leaf votes by RGB cast.
        save_diagnostics: collect and return per-Gaussian diagnostic counters.

    Returns:
        labels      (N,) int32     class id (0/1/2)
        confidence  (N,) float32   fraction of votes for winning class
        diagnostics dict or None   per-Gaussian counters + histogram
    """
    N = xyz.shape[0]

    # Prune near-transparent Gaussians upfront
    if opacity is not None:
        active = sigmoid(opacity) > opacity_thresh
    else:
        active = np.ones(N, dtype=bool)
    active_idx = np.where(active)[0]
    xyz_active = xyz[active_idx]          # (M,3)
    M = len(active_idx)
    print(f"  Active Gaussians (opacity>{opacity_thresh:.3f}): {M:,} / {N:,}")

    # Compute per-Gaussian radius for depth tolerance
    if scales is not None:
        gauss_radius = np.exp(scales[active_idx]).max(axis=1)  # (M,)
        median_radius = float(np.median(gauss_radius))
        print(f"  Median Gaussian radius: {median_radius:.4f}")
    else:
        gauss_radius = None
        median_radius = 0.1

    # float64 (not int32) so the K×K majority kernel can add fractional
    # votes (1/K² per pixel offset) without truncation
    vote_counts = np.zeros((M, n_classes), dtype=np.float64)
    vote_weights = np.zeros((M, n_classes), dtype=np.float64)

    # Diagnostic counters — track WHY a Gaussian ends up unlabelled.
    seen_count       = np.zeros(M, dtype=np.int32)   # projected into frame
    depth_pass_count = np.zeros(M, dtype=np.int32)   # passed depth test
    fg_seen_count    = np.zeros(M, dtype=np.int32)   # depth-passed AND mask=fg

    opac_active = sigmoid(opacity[active_idx]) if opacity is not None else np.ones(M)

    # Auto-detect mask grey-value scheme (pre- vs post-tonemap-fix render).
    # Sets module-global thresholds used by convert_ue_mask_to_labels().
    detect_mask_thresholds(masks_dir)

    cams_with_masks = 0
    depth_rejected_total = 0

    for cam_i, cam in enumerate(cameras):
        mask_path = masks_dir / cam["name"]
        if not mask_path.exists():
            stem = Path(cam["name"]).stem
            candidates = list(masks_dir.glob(f"{stem}.*"))
            if not candidates:
                continue
            mask_path = candidates[0]

        mask_img = load_mask_auto(mask_path)
        mh, mw = mask_img.shape

        # Mask dilation with explicit class priority on overlap.
        #   dilate_priority == "leaves": leaves overwrite trunk at overlap
        #                                (safer when foliage dominates by area)
        #   dilate_priority == "trunk":  trunk wins, branches preserved
        if mask_dilate > 0:
            try:
                from scipy.ndimage import binary_dilation
                dilated = mask_img.copy()
                # Apply in order: last write wins, so the LAST class iterated
                # is the priority one.
                order = [1, 2] if dilate_priority == "leaves" else [2, 1]
                for c in order:
                    bin_c = (mask_img == c)
                    if not bin_c.any():
                        continue
                    grown = binary_dilation(bin_c, iterations=mask_dilate)
                    dilated[grown] = c
                mask_img = dilated
            except ImportError:
                pass

        # Project Gaussians into this camera
        R, t, K = cam["R"], cam["t"], cam["K"]
        pts_c = (xyz_active @ R.T) + t[None, :]   # (M,3)

        in_front = pts_c[:, 2] > 0.1
        if not in_front.any():
            continue

        pc = pts_c[in_front]
        inv_z = 1.0 / pc[:, 2]
        u = pc[:, 0] * inv_z * K[0, 0] + K[0, 2]
        v = pc[:, 1] * inv_z * K[1, 1] + K[1, 2]

        scale_u = mw / cam["w"]
        scale_v = mh / cam["h"]
        ui = np.round(u * scale_u).astype(np.int32)
        vi = np.round(v * scale_v).astype(np.int32)

        in_frame = (ui >= 0) & (ui < mw) & (vi >= 0) & (vi < mh)

        idx_in_front = np.where(in_front)[0]
        idx_in_frame = idx_in_front[in_frame]

        # Diagnostic: counted as "seen" in this camera
        np.add.at(seen_count, idx_in_frame, 1)

        pc_f  = pc[in_frame]
        ui_f  = ui[in_frame]
        vi_f  = vi[in_frame]

        # ── Depth-based occlusion test ───────────────────────────
        depth_buf = _build_depth_buffer(pc_f, ui_f, vi_f, mw, mh)

        if depth_patch_radius > 0:
            # Take min over a (2r+1)² window. Fills single-pixel inf holes
            # for thin branches/twigs so the depth test becomes meaningful.
            r = depth_patch_radius
            nearest_depth = np.full(len(ui_f), np.inf)
            for dy in range(-r, r + 1):
                yy = np.clip(vi_f + dy, 0, mh - 1)
                for dx in range(-r, r + 1):
                    xx = np.clip(ui_f + dx, 0, mw - 1)
                    nearest_depth = np.minimum(nearest_depth, depth_buf[yy, xx])
        else:
            nearest_depth = depth_buf[vi_f, ui_f]

        point_depth = pc_f[:, 2]

        if gauss_radius is not None:
            radii = gauss_radius[idx_in_frame]
            tol = depth_margin * np.maximum(radii, median_radius)
        else:
            tol = depth_margin * median_radius

        depth_ok = point_depth <= (nearest_depth + tol)
        depth_rejected_total += (~depth_ok).sum()

        # Apply depth mask — only depth-passing points vote
        valid = depth_ok
        idx_valid = idx_in_frame[valid]
        v_valid = vi_f[valid]
        u_valid = ui_f[valid]

        # Diagnostic: depth-passing
        np.add.at(depth_pass_count, idx_valid, 1)

        if len(idx_valid) == 0:
            cams_with_masks += 1
            continue

        w_vals = opac_active[idx_valid]

        if vote_kernel <= 1:
            cls_ids = mask_img[v_valid, u_valid].clip(0, n_classes - 1)
            if vote_only_fg:
                fg = cls_ids > 0
                np.add.at(vote_counts,  (idx_valid[fg], cls_ids[fg]), 1)
                np.add.at(vote_weights, (idx_valid[fg], cls_ids[fg]), w_vals[fg])
            else:
                np.add.at(vote_counts,  (idx_valid, cls_ids), 1)
                np.add.at(vote_weights, (idx_valid, cls_ids), w_vals)
            np.add.at(fg_seen_count, idx_valid[cls_ids > 0], 1)
        else:
            half = vote_kernel // 2
            frac = 1.0 / (vote_kernel * vote_kernel)

            # Track fg-seen via centre pixel only (one increment per cam)
            cls_centre = mask_img[v_valid, u_valid].clip(0, n_classes - 1)
            np.add.at(fg_seen_count, idx_valid[cls_centre > 0], 1)

            for dy in range(-half, half + 1):
                vy = np.clip(v_valid + dy, 0, mh - 1)
                for dx in range(-half, half + 1):
                    vx = np.clip(u_valid + dx, 0, mw - 1)
                    cls_ids = mask_img[vy, vx].clip(0, n_classes - 1)
                    if vote_only_fg:
                        fg = cls_ids > 0
                        np.add.at(vote_counts,  (idx_valid[fg], cls_ids[fg]), frac)
                        np.add.at(vote_weights, (idx_valid[fg], cls_ids[fg]), w_vals[fg] * frac)
                    else:
                        np.add.at(vote_counts,  (idx_valid, cls_ids), frac)
                        np.add.at(vote_weights, (idx_valid, cls_ids), w_vals * frac)

        cams_with_masks += 1

    print(f"  Cameras with masks: {cams_with_masks} / {len(cameras)}")
    print(f"  Depth-rejected (cumulative point-cam pairs): {depth_rejected_total:,}")

    # ── Determine labels ─────────────────────────────────────────────────
    # Tree-membership vs class: vote_weights now (with vote_only_fg=True) has
    # zero in column 0, so argmax picks 1 or 2 only for rows with any vote.
    # Rows with no vote get argmax=0, but we mark them as UNMAPPED (-1) so
    # kNN propagation handles them — they only fall to bg if propagation also
    # fails.
    total_weight = vote_weights.sum(axis=1)
    total_votes  = vote_counts.sum(axis=1)
    winning_cls  = vote_weights.argmax(axis=1).astype(np.int32)

    safe_total = np.where(total_weight > 0, total_weight, 1.0)
    confidence = np.where(
        total_weight > 0,
        vote_weights[np.arange(M), winning_cls] / safe_total,
        0.0,
    ).astype(np.float32)

    # Apply min_votes — but mark unmapped (-1) instead of forcing bg.
    low_confidence = total_votes < min_votes
    winning_cls[low_confidence] = -1
    winning_cls[total_votes == 0] = -1
    confidence[low_confidence] = 0.0

    # ── Reject weak foreground assignments ────────────────────────────
    # A Gaussian needs to be seen as foreground from multiple cameras AND in
    # a non-trivial fraction of its depth-passed views to keep a fg label.
    # Otherwise it falls back to UNMAPPED. This stops a single accidental fg
    # mask-hit from pulling ground/sky points into trunk/leaf.
    fg_ratio = fg_seen_count / np.maximum(depth_pass_count, 1)
    weak_fg = (
        (winning_cls > 0) &
        ((fg_seen_count < min_fg_seen) | (fg_ratio < min_fg_ratio))
    )

    # Geometric branch-rescue: a Gaussian with strong 1D linearity that voted
    # trunk from at least one camera is most likely a thin branch. Branches
    # are seen by few cameras almost by definition, so the min_fg_seen=2 cut
    # over-rejects them. Don't demote those.
    n_geom_rescue = 0
    if geom_prior and linearity is not None:
        is_branch = (linearity >= geom_rescue_linear)
        rescue = weak_fg & is_branch & (fg_seen_count >= 1) & (winning_cls == 1)
        n_geom_rescue = int(rescue.sum())
        weak_fg = weak_fg & ~rescue

    n_weak = int(weak_fg.sum())
    winning_cls[weak_fg] = -1
    confidence[weak_fg] = 0.0
    if n_weak or n_geom_rescue:
        msg = (f"  Weak-fg rejection: {n_weak:,} demoted "
               f"(min_fg_seen={min_fg_seen}, min_fg_ratio={min_fg_ratio:.2f})")
        if n_geom_rescue:
            msg += f"  [+ geom branch-rescue: {n_geom_rescue:,} kept]"
        print(msg)

    # ── RGB prior tiebreaker on ambiguous trunk/leaf decisions ──────────
    n_flip_t = n_flip_l = 0
    if rgb_prior and rgb is not None:
        rgb_a = rgb[active_idx]  # (M, 3) in [0,1]
        green_score = rgb_a[:, 1] - np.maximum(rgb_a[:, 0], rgb_a[:, 2])
        brown_score = rgb_a[:, 0] - rgb_a[:, 1] * 0.5
        likely_leaf  = green_score > 0.03
        likely_trunk = brown_score > 0.05

        tw = vote_weights[:, 1]
        lw = vote_weights[:, 2]
        sum_tl = tw + lw
        # "ambiguous" if the loser still has >=35% of the trunk+leaf vote pool
        ratio = np.where(sum_tl > 0, np.minimum(tw, lw) / np.maximum(sum_tl, 1e-9), 0.0)
        ambiguous = (sum_tl > 0) & (ratio > 0.35)

        flip_to_trunk = ambiguous & likely_trunk & (winning_cls == 2)
        flip_to_leaf  = ambiguous & likely_leaf  & (winning_cls == 1)
        n_flip_t = int(flip_to_trunk.sum())
        n_flip_l = int(flip_to_leaf.sum())
        winning_cls[flip_to_trunk] = 1
        winning_cls[flip_to_leaf]  = 2
        if n_flip_t or n_flip_l:
            print(f"  RGB prior tiebreaker: {n_flip_t:,} leaf→trunk, {n_flip_l:,} trunk→leaf")

    # ── Geometric prior tiebreaker (PCA shape descriptors) ─────────────
    n_gflip_t = n_gflip_l = 0
    if geom_prior and linearity is not None:
        # Wood-like: 1D elongated structure (linearity high)
        likely_wood_geom = (linearity >= geom_linear_thresh)
        # Leaf-like: 3D scattered OR 2D planar (canopy fragments or blades)
        likely_leaf_geom = (scattering >= geom_scatter_thresh) | (planarity >= geom_plane_thresh)

        tw = vote_weights[:, 1]
        lw = vote_weights[:, 2]
        sum_tl = tw + lw
        ratio = np.where(sum_tl > 0, np.minimum(tw, lw) / np.maximum(sum_tl, 1e-9), 0.0)
        ambiguous_g = (sum_tl > 0) & (ratio > 0.30)

        # Strong-signal flips: shape must clearly favour one class over the other
        gflip_t = ambiguous_g & likely_wood_geom & ~likely_leaf_geom & (winning_cls == 2)
        gflip_l = ambiguous_g & likely_leaf_geom & ~likely_wood_geom & (winning_cls == 1)
        n_gflip_t = int(gflip_t.sum())
        n_gflip_l = int(gflip_l.sum())
        winning_cls[gflip_t] = 1
        winning_cls[gflip_l] = 2
        if n_gflip_t or n_gflip_l:
            print(f"  Geom prior tiebreaker: {n_gflip_t:,} leaf→trunk, {n_gflip_l:,} trunk→leaf")

    # ── kNN propagation to UNMAPPED points (class-aware, gated) ────────
    # Only fill points with SOME foreground support, or that were never
    # clearly observed as background. Lock ground-like points (many
    # depth-passes with zero foreground) as background — never propagate.
    n_knn_trunk = n_knn_leaf = n_knn_majority = n_ground_locked = n_geom_unlocked = 0
    if knn_smooth > 0:
        from scipy.spatial import cKDTree

        ground_like = (depth_pass_count >= ground_lock_views) & (fg_seen_count == 0)
        # Geometric unlock: high-scattering / non-planar points are unlikely to
        # be ground (ground is planar) — they're more likely floater fragments
        # of canopy that simply never aligned with a fg mask pixel. Let kNN
        # consider them.
        n_geom_unlocked = 0
        if geom_prior and scattering is not None:
            canopy_like = scattering >= geom_scatter_thresh
            unlock = ground_like & canopy_like
            n_geom_unlocked = int(unlock.sum())
            ground_like = ground_like & ~unlock
            if n_geom_unlocked:
                print(f"  Geom ground-unlock: {n_geom_unlocked:,} scattered points "
                      f"unlocked (scattering≥{geom_scatter_thresh})")
        n_ground_locked = int(ground_like.sum())

        unmapped = (
            (winning_cls == -1) &
            ((fg_seen_count > 0) | (depth_pass_count == 0))
        )
        unmapped &= ~ground_like  # belt-and-braces: never propagate into ground

        n_unmapped = int(unmapped.sum())
        n_seeds_total = int((winning_cls > 0).sum())

        if n_ground_locked:
            print(f"  Ground-locked: {n_ground_locked:,} (depth_pass≥{ground_lock_views} "
                  f"& fg_seen=0) — kNN will not touch these")

        if n_unmapped > 0 and n_seeds_total > 0:
            print(f"  kNN propagation: {n_unmapped:,} unmapped (gated), "
                  f"{n_seeds_total:,} seeds")

            if class_aware_knn:
                # Pass 1: trunk seeds (tighter radius — branches are localised,
                # we don't want bark colour bleeding into the canopy)
                trunk_idx = np.where(winning_cls == 1)[0]
                unmapped_idx = np.where(unmapped)[0]
                if len(trunk_idx) > 0:
                    trunk_tree = cKDTree(xyz_active[trunk_idx])
                    trunk_r = knn_radius * 0.5 if knn_radius > 0 else np.inf
                    d, _ = trunk_tree.query(xyz_active[unmapped_idx], k=1,
                                            distance_upper_bound=trunk_r)
                    near_trunk = np.isfinite(d)
                    n_knn_trunk = int(near_trunk.sum())
                    winning_cls[unmapped_idx[near_trunk]] = 1
                    confidence[unmapped_idx[near_trunk]] = 0.3
                    print(f"    trunk pass:  {n_knn_trunk:,} unmapped → trunk (r≤{trunk_r:.3f})")

                # Pass 2: leaves seeds fill still-unmapped.
                # Re-apply the ground_like gate — pass 1's trunk fill could
                # have left -1 on ground points that we must NOT now relabel
                # as leaves.
                still_unmapped = (winning_cls == -1) & ~ground_like
                still_idx = np.where(still_unmapped)[0]
                leaf_idx  = np.where(winning_cls == 2)[0]
                if len(still_idx) > 0 and len(leaf_idx) > 0:
                    leaf_tree = cKDTree(xyz_active[leaf_idx])
                    leaf_r = knn_radius if knn_radius > 0 else np.inf
                    d, _ = leaf_tree.query(xyz_active[still_idx], k=1,
                                           distance_upper_bound=leaf_r)
                    near_leaf = np.isfinite(d)
                    n_knn_leaf = int(near_leaf.sum())
                    winning_cls[still_idx[near_leaf]] = 2
                    confidence[still_idx[near_leaf]] = 0.3
                    print(f"    leaf pass:   {n_knn_leaf:,} unmapped → leaves (r≤{leaf_r:.3f})")
            else:
                # Majority-vote k-NN over all foreground seeds (single-pass)
                seed_mask = winning_cls > 0
                seed_idx = np.where(seed_mask)[0]
                unmapped_idx = np.where(unmapped)[0]
                seed_tree = cKDTree(xyz_active[seed_idx])
                seed_cls  = winning_cls[seed_idx]
                ub = knn_radius if knn_radius > 0 else np.inf
                dists, nbrs = seed_tree.query(xyz_active[unmapped_idx],
                                              k=knn_smooth, distance_upper_bound=ub)
                if knn_smooth == 1:
                    dists = dists[:, None]
                    nbrs = nbrs[:, None]
                valid_n = np.isfinite(dists)
                min_seeds = max(2, knn_smooth // 2)
                elig = valid_n.sum(axis=1) >= min_seeds
                if elig.any():
                    nbr_cls = np.where(valid_n,
                                       seed_cls[np.minimum(nbrs, len(seed_idx) - 1)], -1)
                    best_count = np.zeros(len(unmapped_idx))
                    best_class = np.zeros(len(unmapped_idx), dtype=np.int32)
                    for c in range(1, n_classes):
                        cnt = (nbr_cls == c).sum(axis=1)
                        wins = cnt > best_count
                        best_count = np.where(wins, cnt, best_count)
                        best_class = np.where(wins, c, best_class)
                    apply_m = elig & (best_count > 0)
                    n_knn_majority = int(apply_m.sum())
                    winning_cls[unmapped_idx[apply_m]] = best_class[apply_m]
                    confidence[unmapped_idx[apply_m]] = 0.3
                    print(f"    majority k-NN: {n_knn_majority:,} unmapped → fg (min_seeds={min_seeds})")

    # Remaining unmapped after all propagation → background
    winning_cls[winning_cls == -1] = 0

    # Map back to full-size arrays
    labels_full     = np.zeros(N, dtype=np.int32)
    confidence_full = np.zeros(N, dtype=np.float32)
    labels_full[active_idx]     = winning_cls
    confidence_full[active_idx] = confidence

    for c in range(n_classes):
        pct = 100 * (labels_full == c).sum() / N
        print(f"  Class {c} ({CLASS_NAMES.get(c,'?'):12s}): "
              f"{(labels_full == c).sum():7,} Gaussians  ({pct:.1f}%)")

    # ── Diagnostics histogram ─────────────────────────────────────────
    diag = None
    if save_diagnostics:
        n_never_seen   = int((seen_count == 0).sum())
        n_seen_no_dpth = int(((seen_count > 0) & (depth_pass_count == 0)).sum())
        n_dpth_no_fg   = int(((depth_pass_count > 0) & (fg_seen_count == 0)).sum())
        n_fg_seen      = int((fg_seen_count > 0).sum())
        diag = {
            "active_gaussians": int(M),
            "cams_with_masks":  int(cams_with_masks),
            "depth_rejected_pairs": int(depth_rejected_total),
            "weak_fg_rejected": int(n_weak),
            "geom_branch_rescued": int(n_geom_rescue),
            "ground_locked":    int(n_ground_locked),
            "geom_ground_unlocked": int(n_geom_unlocked),
            "rgb_prior_flips":  {"leaf_to_trunk": n_flip_t, "trunk_to_leaf": n_flip_l},
            "geom_prior_flips": {"leaf_to_trunk": n_gflip_t, "trunk_to_leaf": n_gflip_l},
            "knn_propagation":  {
                "trunk_pass": n_knn_trunk,
                "leaf_pass":  n_knn_leaf,
                "majority":   n_knn_majority,
            },
            "histogram": {
                "never_projected":                       n_never_seen,
                "seen_but_all_depth_rejected":           n_seen_no_dpth,
                "depth_passed_but_only_bg_pixels":       n_dpth_no_fg,
                "saw_foreground_pixel_at_least_once":    n_fg_seen,
            },
            # Per-Gaussian arrays (M-sized, in active-Gaussian order)
            "per_active": {
                "active_idx":       active_idx.astype(np.int64),
                "seen_count":       seen_count,
                "depth_pass_count": depth_pass_count,
                "fg_seen_count":    fg_seen_count,
                "vote_counts":      vote_counts,
                "vote_weights":     vote_weights,
            },
        }
        print("\n  Diagnostics (of active Gaussians):")
        for k, v in diag["histogram"].items():
            pct = 100 * v / max(M, 1)
            print(f"    {k:42s} {v:>10,}  ({pct:5.1f}%)")

    return labels_full, confidence_full, diag


# ═══════════════════════════════════════════════════════════════════════════════
# PLY export (with semantic colour)
# ═══════════════════════════════════════════════════════════════════════════════

def export_labelled_ply(
    path:       Path,
    xyz:        np.ndarray,   # (N,3)
    rgb:        np.ndarray,   # (N,3) float in [0,1]
    labels:     np.ndarray,   # (N,) int
    confidence: np.ndarray,   # (N,) float
    opacity:    np.ndarray,   # (N,) float (raw logit)
    use_label_colour: bool = False,
) -> None:
    """Write ASCII PLY with positions, colours, class_id, confidence."""
    N = xyz.shape[0]

    if use_label_colour:
        vis_rgb = np.zeros((N, 3), dtype=np.uint8)
        for cls_id, col in CLASS_COLORS_VIS.items():
            vis_rgb[labels == cls_id] = col
    else:
        vis_rgb = (rgb * 255).clip(0, 255).astype(np.uint8)

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {N}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("property int class_id\n")
        f.write("property float confidence\n")
        f.write("property float opacity\n")
        f.write("end_header\n")
        op = sigmoid(opacity)
        for i in range(N):
            r, g, b = int(vis_rgb[i, 0]), int(vis_rgb[i, 1]), int(vis_rgb[i, 2])
            f.write(f"{xyz[i,0]:.6f} {xyz[i,1]:.6f} {xyz[i,2]:.6f} "
                    f"{r} {g} {b} "
                    f"{int(labels[i])} {confidence[i]:.4f} {op[i]:.4f}\n")

    print(f"  Exported {N:,} points -> {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# Evaluation helpers
# ═══════════════════════════════════════════════════════════════════════════════

def render_predicted_masks(
    xyz:       np.ndarray,
    labels:    np.ndarray,
    confidence: np.ndarray,
    cameras:   list,
    output_dir: Path,
    conf_thresh: float = 0.3,
    splat_render: bool = False,
    gauss_world_radius: np.ndarray = None,
    splat_scale: float = 1.0,
    splat_max_px: int = 8,
) -> None:
    """Render predicted semantic masks by projecting labelled Gaussians.

    Two render modes:
      * point  (default): one pixel per Gaussian centroid. Cheap, but the
        sparse stipple under-counts coverage so IoU against a dense GT mask
        is a pessimistic lower bound.
      * splat  (splat_render=True): each Gaussian additionally fills a small
        disk sized by its *projected* radius (world scale × focal / depth),
        approximating the finite footprint a 3DGS primitive actually
        rasterises. Implemented as a per-class dilation of the point render
        by the per-class median projected radius, filling only background
        gaps (never overwriting an already-painted nearer class). This is the
        faithful representation of splat coverage, not metric gaming.
    """
    pred_dir = output_dir / "masks_pred"
    pred_dir.mkdir(parents=True, exist_ok=True)
    if splat_render:
        from scipy.ndimage import binary_dilation

    for cam in cameras:
        h, w = cam["h"], cam["w"]
        R, t, K = cam["R"], cam["t"], cam["K"]

        pts_c = (xyz @ R.T) + t[None, :]
        in_front = pts_c[:, 2] > 0.1
        if not in_front.any():
            continue

        pc = pts_c[in_front]
        lc = labels[in_front]
        cc = confidence[in_front]
        wr = gauss_world_radius[in_front] if (splat_render and gauss_world_radius is not None) else None

        inv_z = 1.0 / pc[:, 2]
        u = pc[:, 0] * inv_z * K[0, 0] + K[0, 2]
        v = pc[:, 1] * inv_z * K[1, 1] + K[1, 2]
        ui = np.round(u).astype(np.int32)
        vi = np.round(v).astype(np.int32)
        in_frame = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)

        pc_f  = pc[in_frame]
        lc_f  = lc[in_frame]
        cc_f  = cc[in_frame]
        ui_f  = ui[in_frame]
        vi_f  = vi[in_frame]
        wr_f  = wr[in_frame] if wr is not None else None

        order = np.argsort(pc_f[:, 2])
        pc_f  = pc_f[order];  lc_f = lc_f[order]
        cc_f  = cc_f[order];  ui_f = ui_f[order];  vi_f = vi_f[order]
        if wr_f is not None:
            wr_f = wr_f[order]

        mask_pred = np.zeros((h, w), dtype=np.uint8)
        depth_buf = np.full((h, w), np.inf)

        for idx in range(len(ui_f)):
            if cc_f[idx] < conf_thresh:
                continue
            pu, pv = ui_f[idx], vi_f[idx]
            d = pc_f[idx, 2]
            if d < depth_buf[pv, pu]:
                depth_buf[pv, pu] = d
                mask_pred[pv, pu] = lc_f[idx]

        # ── Splat fill: dilate each fg class by its median projected radius ──
        if splat_render and wr_f is not None:
            keep = cc_f >= conf_thresh
            for c in (1, 2):  # trunk then leaves (leaves win shared gaps)
                sel = keep & (lc_f == c)
                if not sel.any():
                    continue
                # projected pixel radius = world_radius * focal / depth
                rpx = wr_f[sel] * K[0, 0] / pc_f[sel, 2] * splat_scale
                med = float(np.median(rpx))
                rr = int(np.clip(round(med), 1, splat_max_px))
                grown = binary_dilation(mask_pred == c, iterations=rr)
                fill = grown & (mask_pred == 0)   # only fill background gaps
                mask_pred[fill] = c

        # Map label IDs → greyscale that round-trips through the SAME
        # convert_ue_mask_to_labels() thresholds used on the GT masks.
        # If the GT was rendered with the tone-mapper-fix scheme (so
        # wood_min=219, foliage_min=245), we must NOT write trunk pixels at
        # the legacy 212 value — they'd be re-decoded as background and trunk
        # IoU would be 0 even with correct labels.
        if _MASK_THRESHOLDS is not None:
            wood_min, foliage_min = _MASK_THRESHOLDS
            # Pick a value comfortably inside each band
            trunk_val   = min(255, int(wood_min) + 8)
            foliage_val = min(255, int(foliage_min) + 8)
        else:
            trunk_val, foliage_val = 212, 255  # legacy
        _GREY_MAP = np.array([0, trunk_val, foliage_val], dtype=np.uint8)
        mask_pred_grey = _GREY_MAP[mask_pred]

        out_path = pred_dir / cam["name"]
        out_path.parent.mkdir(parents=True, exist_ok=True)  # safe if name has subdirs
        Image.fromarray(mask_pred_grey, mode="L").save(out_path)

    print(f"  Predicted masks saved -> {pred_dir}")
    print(f"  (greyscale: 0=bg, 212=trunk, 255=leaves — viewable by eye)")


def evaluate_masks(masks_dir: Path, pred_dir: Path, n_classes: int = N_CLASSES,
                   only_stems: set = None) -> dict:
    """Compute per-class IoU and mIoU from GT vs predicted mask directories.

    If only_stems is given (set of filename stems), restrict the evaluation to
    those views only — used for held-out test-set evaluation.
    """
    mask_files = sorted(masks_dir.glob("*.png"))
    if only_stems is not None:
        mask_files = [m for m in mask_files if m.stem in only_stems]
    confusion  = np.zeros((n_classes, n_classes), dtype=np.int64)

    matched = 0
    for mf in mask_files:
        pf = pred_dir / mf.name
        if not pf.exists():
            continue
        gt   = load_mask_auto(mf)
        pred = load_mask_auto(pf)
        if gt.shape != pred.shape:
            pred = np.array(Image.fromarray(pred).resize(
                (gt.shape[1], gt.shape[0]), Image.NEAREST))
        gt   = gt.clip(0, n_classes - 1)
        pred = pred.clip(0, n_classes - 1)
        np.add.at(confusion, (gt.ravel(), pred.ravel()), 1)
        matched += 1

    if matched == 0:
        return {"error": "no matching mask pairs found"}

    iou = {}
    for c in range(n_classes):
        inter = confusion[c, c]
        union = confusion[c, :].sum() + confusion[:, c].sum() - inter
        iou[CLASS_NAMES.get(c, str(c))] = float(inter / union) if union > 0 else 0.0

    miou = float(np.mean(list(iou.values())))
    acc  = float(np.diag(confusion).sum() / confusion.sum())

    return {
        "miou":        miou,
        "per_class_iou": iou,
        "pixel_accuracy": acc,
        "matched_pairs":  matched,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="Lift semantic labels onto trained 3DGS model (tree01)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--ply",         required=True,
                    help="Path to trained gaussian-splatting PLY (point_cloud.ply)")
    ap.add_argument("--colmap_dir",  required=True,
                    help="Path to COLMAP TXT directory (cameras.txt, images.txt)")
    ap.add_argument("--masks_dir",   required=True,
                    help="Directory of uint8 semantic masks (from generate_masks_tree.py)")
    ap.add_argument("--images_dir",  default="",
                    help="Directory of input images (for mask/camera name matching)")
    ap.add_argument("--output_dir",  required=True,
                    help="Output directory for labelled PLY, masks, results")
    ap.add_argument("--opacity_thresh", type=float, default=0.003,
                    help="Minimum opacity to include a Gaussian. Default: 0.003")
    ap.add_argument("--depth_margin", type=float, default=8.0,
                    help="Depth tolerance multiplier for occlusion test (in units "
                         "of Gaussian radius). Higher → more lenient. Default: 8.0")
    ap.add_argument("--depth_patch_radius", type=int, default=1,
                    help="Radius for patch-min depth test: nearest-depth is the min "
                         "over a (2r+1)² window. 0 = single-pixel. Default: 1")
    ap.add_argument("--conf_thresh",    type=float, default=0.3,
                    help="Minimum label confidence for predicted mask rendering. Default: 0.3")
    ap.add_argument("--mask_dilate", type=int, default=0,
                    help="Pixels to dilate non-bg mask regions before voting. "
                         "0 = no dilation (default; safer for tree/ground boundary).")
    ap.add_argument("--dilate_priority", choices=["leaves", "trunk"], default="trunk",
                    help="At mask-dilation overlap: 'trunk' (default) protects "
                         "branches; 'leaves' lets foliage overwrite.")
    ap.add_argument("--vote_kernel", type=int, default=3,
                    help="Side length (odd) of voting neighborhood. 1=single-pixel, "
                         "3 = 3×3 majority vote (default). Robust to pose drift.")
    ap.add_argument("--allow_bg_votes", action="store_true",
                    help="LEGACY: let background pixels cast class votes. New "
                         "default behaviour is to only vote on fg (trunk/leaves) "
                         "pixels — bg pixels are tracked as diagnostics only.")
    ap.add_argument("--min_votes", type=int, default=1,
                    help="Minimum votes to keep a label (else point is UNMAPPED, "
                         "subject to kNN propagation). Default: 1")
    ap.add_argument("--min_fg_seen", type=int, default=2,
                    help="Reject foreground labels backed by fewer than this many "
                         "cameras (the Gaussian falls back to UNMAPPED). Prevents "
                         "one accidental fg hit labelling ground points. Default: 2")
    ap.add_argument("--min_fg_ratio", type=float, default=0.20,
                    help="Reject foreground labels where fg_seen / depth_pass < this "
                         "ratio. Default: 0.20")
    ap.add_argument("--ground_lock_views", type=int, default=2,
                    help="Lock a Gaussian as background (block kNN from claiming it) "
                         "if it had depth-passed in this many cameras and saw zero "
                         "foreground pixels. Default: 2")
    ap.add_argument("--knn_smooth", type=int, default=8,
                    help="kNN propagation k for unmapped points. 0 disables. "
                         "Default: 8")
    ap.add_argument("--knn_radius", type=float, default=0.015,
                    help="Max distance for kNN propagation (scene units). "
                         "0 = unlimited (unsafe). Default: 0.015")
    ap.add_argument("--no_class_aware_knn", action="store_true",
                    help="Disable class-aware kNN; revert to single-pass majority "
                         "over all foreground seeds.")
    ap.add_argument("--no_rgb_prior", action="store_true",
                    help="Disable RGB tiebreaker on ambiguous trunk/leaf votes.")
    ap.add_argument("--no_geom_prior", action="store_true",
                    help="Disable PCA-shape geometric prior + branch-rescue + "
                         "ground-unlock heuristics.")
    ap.add_argument("--geom_k", type=int, default=20,
                    help="k for PCA-feature kNN neighbourhood. Default: 20")
    ap.add_argument("--geom_linear_thresh", type=float, default=0.6,
                    help="Linearity threshold for 'wood-like' shape. Default: 0.6")
    ap.add_argument("--geom_scatter_thresh", type=float, default=0.35,
                    help="Scattering threshold for 'foliage-like' shape and for "
                         "ground-unlock (canopy floaters). Default: 0.35")
    ap.add_argument("--geom_plane_thresh", type=float, default=0.55,
                    help="Planarity threshold for 'leaf-blade-like' shape. Default: 0.55")
    ap.add_argument("--geom_rescue_linear", type=float, default=0.7,
                    help="Linearity threshold above which weak-fg trunk labels "
                         "are protected from demotion (branch-rescue). Default: 0.7")
    ap.add_argument("--no_diagnostics", action="store_true",
                    help="Skip diagnostics collection / NPZ export.")
    ap.add_argument("--device", default="cpu",
                    help="Device hint (currently CPU-only lifting). Default: cpu")
    ap.add_argument("--no_render_masks", action="store_true",
                    help="Skip rendering predicted masks (faster)")
    ap.add_argument("--splat_render", action="store_true",
                    help="Render predicted masks as splats (per-class projected-"
                         "radius dilation) instead of one pixel per Gaussian. "
                         "Faithfully accounts for each Gaussian's footprint; "
                         "raises IoU by removing the sparse-stipple artifact.")
    ap.add_argument("--splat_scale", type=float, default=1.5,
                    help="Multiplier on each Gaussian's projected radius when "
                         "splatting. Default: 1.5")
    ap.add_argument("--splat_max_px", type=int, default=8,
                    help="Cap on splat dilation radius in pixels. Default: 8")
    ap.add_argument("--eval_holdout", type=float, default=0.0,
                    help="If >0, hold out this fraction of views from voting and "
                         "evaluate ONLY on them — a proper train/test split that "
                         "measures view-generalisation rather than round-trip "
                         "self-consistency. Writes lift_results_holdout.json and "
                         "leaves the normal outputs untouched. Default: 0 (off).")
    ap.add_argument("--holdout_seed", type=int, default=42,
                    help="Seed for the deterministic held-out view split. Default: 42")
    args = ap.parse_args()

    t_start = time.time()

    ply_path    = Path(args.ply)
    colmap_dir  = Path(args.colmap_dir)
    masks_dir   = Path(args.masks_dir)
    output_dir  = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  Semantic Label Lifting — tree01  (3 classes)")
    print(f"  PLY      : {ply_path}")
    print(f"  COLMAP   : {colmap_dir}")
    print(f"  Masks    : {masks_dir}")
    print(f"  Output   : {output_dir}")
    print("=" * 60)

    # ── Load model ────────────────────────────────────────────────────────────
    print("\n[1/5] Loading Gaussian model ...")
    gaussians = load_gaussians_from_ply(ply_path)
    xyz     = gaussians["xyz"].astype(np.float64)
    opacity = gaussians.get("opacity", np.zeros(len(xyz), dtype=np.float32))
    f_dc    = gaussians.get("f_dc", np.zeros((len(xyz), 3), dtype=np.float32))
    scales  = gaussians.get("scales", None)
    rgb     = sh_dc_to_rgb(f_dc)
    # World-space isotropic radius per Gaussian (mean of exp(log-scales)) —
    # used by the splat renderer to size each primitive's projected footprint.
    if scales is not None:
        gauss_world_radius = np.exp(scales).mean(axis=1).astype(np.float64)
    else:
        gauss_world_radius = None

    # ── Load cameras ──────────────────────────────────────────────────────────
    print("\n[2/5] Loading COLMAP cameras ...")
    cameras = load_colmap_txt(colmap_dir)

    # ── Optional held-out train/test split ────────────────────────────────────
    holdout_test_cams = None
    cameras_for_voting = cameras
    if args.eval_holdout > 0:
        rng = np.random.default_rng(args.holdout_seed)
        n = len(cameras)
        idx = np.arange(n)
        rng.shuffle(idx)
        n_test = max(1, int(round(n * args.eval_holdout)))
        test_set = set(int(i) for i in idx[:n_test])
        cameras_for_voting = [c for i, c in enumerate(cameras) if i not in test_set]
        holdout_test_cams  = [c for i, c in enumerate(cameras) if i in test_set]
        print(f"  HELD-OUT SPLIT: {len(cameras_for_voting)} train / "
              f"{len(holdout_test_cams)} test views "
              f"(holdout={args.eval_holdout:.0%}, seed={args.holdout_seed})")

    # ── Geometric features (PCA on ACTIVE Gaussians) ─────────────────────────
    geom_linearity = geom_planarity = geom_scattering = geom_verticality = None
    if not args.no_geom_prior:
        print("\n[2b/5] Computing geometric shape descriptors ...")
        opacity_thresh = args.opacity_thresh
        active_mask_for_geom = sigmoid(opacity) > opacity_thresh
        active_xyz_for_geom = xyz[active_mask_for_geom]
        (geom_linearity, geom_planarity,
         geom_scattering, geom_verticality) = compute_geometric_features(
            active_xyz_for_geom, k=args.geom_k)

    # ── Label lifting ─────────────────────────────────────────────────────────
    print("\n[3/5] Multi-view label lifting (with depth occlusion) ...")
    labels, confidence, diag = lift_labels(
        xyz                 = xyz,
        cameras             = cameras_for_voting,
        masks_dir           = masks_dir,
        n_classes           = N_CLASSES,
        opacity             = opacity,
        scales              = scales,
        rgb                 = rgb,
        opacity_thresh      = args.opacity_thresh,
        depth_margin        = args.depth_margin,
        depth_patch_radius  = args.depth_patch_radius,
        mask_dilate         = args.mask_dilate,
        dilate_priority     = args.dilate_priority,
        vote_kernel         = args.vote_kernel,
        vote_only_fg        = not args.allow_bg_votes,
        min_votes           = args.min_votes,
        min_fg_seen         = args.min_fg_seen,
        min_fg_ratio        = args.min_fg_ratio,
        ground_lock_views   = args.ground_lock_views,
        knn_smooth          = args.knn_smooth,
        knn_radius          = args.knn_radius,
        class_aware_knn     = not args.no_class_aware_knn,
        rgb_prior           = not args.no_rgb_prior,
        linearity           = geom_linearity,
        planarity           = geom_planarity,
        scattering          = geom_scattering,
        verticality         = geom_verticality,
        geom_prior          = not args.no_geom_prior,
        geom_linear_thresh  = args.geom_linear_thresh,
        geom_scatter_thresh = args.geom_scatter_thresh,
        geom_plane_thresh   = args.geom_plane_thresh,
        geom_rescue_linear  = args.geom_rescue_linear,
        save_diagnostics    = not args.no_diagnostics,
    )

    # ── Held-out evaluation branch (purely additive, non-destructive) ─────────
    # Votes were cast on train views only. Render + evaluate ONLY on the
    # held-out test views, write lift_results_holdout.json, and exit WITHOUT
    # touching the normal labelled PLY / masks_pred / lift_results.json.
    if holdout_test_cams is not None:
        print("\n[holdout] rendering predicted masks on held-out test views ...")
        holdout_pred_dir = output_dir / "masks_pred_holdout"
        # clear any previous holdout preds so stale views don't pollute eval
        if holdout_pred_dir.exists():
            for f in holdout_pred_dir.glob("*.png"):
                f.unlink()
        render_predicted_masks(
            xyz=xyz, labels=labels, confidence=confidence,
            cameras=holdout_test_cams, output_dir=output_dir,
            conf_thresh=args.conf_thresh,
            splat_render=args.splat_render, gauss_world_radius=gauss_world_radius,
            splat_scale=args.splat_scale, splat_max_px=args.splat_max_px,
        )
        # render_predicted_masks writes to output_dir/masks_pred — move to holdout dir
        default_pred = output_dir / "masks_pred"
        holdout_pred_dir.mkdir(parents=True, exist_ok=True)
        test_stems = set(Path(c["name"]).stem for c in holdout_test_cams)
        for f in default_pred.glob("*.png"):
            if f.stem in test_stems:
                f.replace(holdout_pred_dir / f.name)

        metrics = evaluate_masks(masks_dir, holdout_pred_dir, only_stems=test_stems)
        holdout_results = {
            "mode": "held_out_view_split",
            "holdout_fraction": args.eval_holdout,
            "holdout_seed": args.holdout_seed,
            "n_train_views": len(cameras_for_voting),
            "n_test_views": len(holdout_test_cams),
            "semantic": metrics,
            "label_distribution": {
                CLASS_NAMES.get(c, str(c)): int((labels == c).sum())
                for c in range(N_CLASSES)
            },
            "total_gaussians": int(len(labels)),
            "elapsed_s": round(time.time() - t_start, 2),
        }
        out_json = output_dir / "lift_results_holdout.json"
        with open(out_json, "w") as f:
            json.dump(holdout_results, f, indent=2)
        print("\n--- HELD-OUT semantic evaluation (test views only) ---")
        for k, v in metrics.items():
            if k == "per_class_iou":
                for cls, iou in v.items():
                    print(f"  IoU {cls:12s}: {iou:.4f}")
            else:
                print(f"  {k:20s}: {v}")
        print(f"\n[holdout] wrote {out_json}")
        print(f"[holdout] done in {time.time() - t_start:.1f}s "
              f"(normal outputs left untouched)")
        return

    # ── Export labelled PLY ───────────────────────────────────────────────────
    print("\n[4/5] Exporting PLY ...")
    ply_out = output_dir / "tree01_labelled.ply"
    export_labelled_ply(ply_out, xyz, rgb, labels, confidence, opacity,
                        use_label_colour=False)

    ply_vis = output_dir / "tree01_labelled_coloured.ply"
    export_labelled_ply(ply_vis, xyz, rgb, labels, confidence, opacity,
                        use_label_colour=True)

    # ── Render predicted masks + evaluate ─────────────────────────────────────
    results = {}
    if not args.no_render_masks:
        print("\n[5/5] Rendering predicted masks + evaluating ...")
        render_predicted_masks(
            xyz=xyz, labels=labels, confidence=confidence,
            cameras=cameras, output_dir=output_dir,
            conf_thresh=args.conf_thresh,
            splat_render=args.splat_render, gauss_world_radius=gauss_world_radius,
            splat_scale=args.splat_scale, splat_max_px=args.splat_max_px,
        )
        pred_dir = output_dir / "masks_pred"
        metrics  = evaluate_masks(masks_dir, pred_dir)
        results["semantic"] = metrics
        print()
        print("--- Semantic evaluation ---")
        for k, v in metrics.items():
            if k == "per_class_iou":
                for cls, iou in v.items():
                    print(f"  IoU {cls:12s}: {iou:.4f}")
            else:
                print(f"  {k:20s}: {v}")
    else:
        print("\n[5/5] Skipping mask rendering (--no_render_masks).")

    # ── Save results JSON ─────────────────────────────────────────────────────
    results["label_distribution"] = {
        CLASS_NAMES.get(c, str(c)): int((labels == c).sum())
        for c in range(N_CLASSES)
    }
    results["total_gaussians"] = int(len(labels))
    results["elapsed_s"]       = round(time.time() - t_start, 2)

    # Embed diagnostic histograms in JSON, dump per-Gaussian arrays to .npz
    if diag is not None:
        results["diagnostics"] = {
            "active_gaussians":     diag["active_gaussians"],
            "cams_with_masks":      diag["cams_with_masks"],
            "depth_rejected_pairs": diag["depth_rejected_pairs"],
            "weak_fg_rejected":     diag["weak_fg_rejected"],
            "geom_branch_rescued":  diag["geom_branch_rescued"],
            "ground_locked":        diag["ground_locked"],
            "geom_ground_unlocked": diag["geom_ground_unlocked"],
            "rgb_prior_flips":      diag["rgb_prior_flips"],
            "geom_prior_flips":     diag["geom_prior_flips"],
            "knn_propagation":      diag["knn_propagation"],
            "histogram":            diag["histogram"],
        }
        npz_path = output_dir / "lift_diagnostics.npz"
        np.savez_compressed(npz_path, **diag["per_active"])
        results["diagnostics"]["per_gaussian_npz"] = str(npz_path.name)
        print(f"  Diagnostics NPZ -> {npz_path}")

    results_path = output_dir / "lift_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    elapsed = time.time() - t_start
    print()
    print("=" * 60)
    print(f"  Label lifting complete in {elapsed:.1f}s")
    print(f"  Labelled PLY  -> {ply_out}")
    print(f"  Coloured PLY  -> {ply_vis}")
    print(f"  Results JSON  -> {results_path}")
    print("=" * 60)
    print()
    print("Sync results back to local machine:")
    print("  bash sync_from_runpod.sh tree01")


if __name__ == "__main__":
    main()
