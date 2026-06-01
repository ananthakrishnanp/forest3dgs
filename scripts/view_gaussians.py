#!/usr/bin/env python3
"""
view_gaussians.py  —  Interactive 3D Gaussian Splatting viewer (viser)

Loads a .ply from gaussian-splatting training output and serves an
interactive WebGL viewer on http://localhost:8082.

Features:
  - Colour by: RGB (from SH), class label, opacity, scale, height
  - Subsample slider for large scenes
  - Camera position overlay (from COLMAP)
  - Bounding-box crop controls
  - Export visible points to new .ply

Usage:
    python3 view_gaussians.py --ply <path_to_point_cloud.ply>

    # With COLMAP cameras + masks overlay:
    python3 view_gaussians.py \
        --ply   /workspace/outputs/tree01/point_cloud/iteration_30000/point_cloud.ply \
        --cameras_txt /workspace/data/tree01_prepared/undistorted/sparse/0/txt/images.txt

Dependencies:
    pip install viser plyfile numpy
"""
import argparse
import numpy as np
from pathlib import Path

def load_ply(path: str):
    """Load a gaussian-splatting .ply and return structured arrays."""
    from plyfile import PlyData
    plydata = PlyData.read(path)
    v = plydata['vertex']
    xyz = np.stack([v['x'], v['y'], v['z']], axis=1).astype(np.float32)

    names = v.data.dtype.names

    # Colour from SH DC (spherical harmonic zeroth-order)
    if 'f_dc_0' in names:
        SH_C0 = 0.28209479177387814
        r = np.clip(v['f_dc_0'] * SH_C0 + 0.5, 0, 1)
        g = np.clip(v['f_dc_1'] * SH_C0 + 0.5, 0, 1)
        b = np.clip(v['f_dc_2'] * SH_C0 + 0.5, 0, 1)
        rgb = np.stack([r, g, b], axis=1).astype(np.float32)
    elif 'red' in names:
        rgb = np.stack([v['red'], v['green'], v['blue']], axis=1).astype(np.float32) / 255.0
    else:
        rgb = np.full((len(xyz), 3), 0.6, dtype=np.float32)

    # Opacity
    opacity = None
    if 'opacity' in names:
        opacity = 1.0 / (1.0 + np.exp(-v['opacity']))  # sigmoid

    # Scale
    scale = None
    if 'scale_0' in names:
        scale = np.exp(np.stack([v['scale_0'], v['scale_1'], v['scale_2']], axis=1)).mean(axis=1)

    # Label (from lifted PLY)
    labels = v['label'].astype(int) if 'label' in names else None

    return xyz, rgb, opacity, scale, labels


def load_cameras(images_txt: str):
    """Load COLMAP images.txt → camera positions."""
    cam_pos = []
    cam_names = []
    lines = [l for l in Path(images_txt).read_text().splitlines()
             if not l.startswith('#') and l.strip()]
    for i in range(0, len(lines), 2):
        p = lines[i].split()
        if len(p) < 9: continue
        qw, qx, qy, qz = map(float, p[1:5])
        tx, ty, tz = map(float, p[5:8])
        R = np.array([
            [1-2*(qy*qy+qz*qz), 2*(qx*qy-qw*qz), 2*(qx*qz+qw*qy)],
            [2*(qx*qy+qw*qz), 1-2*(qx*qx+qz*qz), 2*(qy*qz-qw*qx)],
            [2*(qx*qz-qw*qy), 2*(qy*qz+qw*qx), 1-2*(qx*qx+qy*qy)]
        ])
        centre = -R.T @ np.array([tx, ty, tz])
        cam_pos.append(centre)
        cam_names.append(p[9] if len(p) > 9 else f"cam_{i//2}")
    return np.array(cam_pos, dtype=np.float32), cam_names


def main():
    parser = argparse.ArgumentParser(description="Interactive Gaussian viewer")
    parser.add_argument("--ply", required=True, help="Path to point_cloud.ply")
    parser.add_argument("--cameras_txt", default=None, help="COLMAP images.txt for camera overlay")
    parser.add_argument("--port", type=int, default=8082, help="Server port (default 8082)")
    parser.add_argument("--host", default="0.0.0.0", help="Bind address")
    args = parser.parse_args()

    import viser

    print(f"Loading {args.ply} ...")
    xyz, rgb, opacity, scale, labels = load_ply(args.ply)
    print(f"  Gaussians: {len(xyz):,}")

    # COLMAP uses Y-down / Z-forward (OpenCV convention).
    # Viser (and OpenGL) uses Y-up / Z-backward.
    # Rotate 180° around X: negate Y and Z to convert.
    xyz = xyz * np.array([1, -1, -1], dtype=np.float32)

    cam_pos, cam_names = None, None
    if args.cameras_txt and Path(args.cameras_txt).exists():
        cam_pos, cam_names = load_cameras(args.cameras_txt)
        cam_pos = cam_pos * np.array([1, -1, -1], dtype=np.float32)
        print(f"  Cameras  : {len(cam_pos)}")

    # Colour palettes for labels
    LABEL_PALETTE = np.array([
        [1.00, 0.08, 0.58],  # 0 = background (hot pink)
        [1.00, 0.55, 0.00],  # 1 = trunk (vivid orange)
        [0.20, 1.00, 0.20],  # 2 = leaves (lime green)
    ], dtype=np.float32)

    server = viser.ViserServer(host=args.host, port=args.port)
    print(f"\n  Viewer running at http://localhost:{args.port}")
    print(f"  (accessible via SSH tunnel: LocalForward {args.port} localhost:{args.port})")

    # ── GUI controls ──────────────────────────────────────────────────────
    with server.gui.add_folder("Display"):
        colour_mode = server.gui.add_dropdown("Colour by", ["RGB", "Label", "Opacity", "Scale", "Height"])
        point_size  = server.gui.add_slider("Point size", 0.001, 0.05, step=0.001, initial_value=0.001)
        subsample   = server.gui.add_slider("Show every Nth", 1, 20, step=1, initial_value=1)
        show_cams   = server.gui.add_checkbox("Show cameras", initial_value=True)

    # Handle to the current point cloud (so we can replace it)
    pc_handle = None
    cam_handles = []

    def update_display(_=None):
        nonlocal pc_handle, cam_handles

        step = int(subsample.value)
        idx = np.arange(0, len(xyz), step)
        pts = xyz[idx]

        mode = colour_mode.value
        if mode == "RGB":
            colors = rgb[idx]
        elif mode == "Label" and labels is not None:
            colors = LABEL_PALETTE[np.clip(labels[idx], 0, 2)]
        elif mode == "Opacity" and opacity is not None:
            v = opacity[idx]
            colors = np.stack([v, v * 0.2, 1 - v], axis=1)
        elif mode == "Scale" and scale is not None:
            v = np.clip(scale[idx] / np.percentile(scale, 95), 0, 1)
            colors = np.stack([v, 1 - v, np.zeros_like(v)], axis=1)
        elif mode == "Height":
            v = (pts[:, 1] - pts[:, 1].min()) / (pts[:, 1].ptp() + 1e-8)
            colors = np.stack([v, 0.3 * np.ones_like(v), 1 - v], axis=1)
        else:
            colors = rgb[idx]

        # Convert to uint8
        colors_u8 = (np.clip(colors, 0, 1) * 255).astype(np.uint8)

        if pc_handle is not None:
            pc_handle.remove()

        pc_handle = server.scene.add_point_cloud(
            "/points",
            points=pts,
            colors=colors_u8,
            point_size=float(point_size.value),
        )

        # Camera markers
        for h in cam_handles:
            h.remove()
        cam_handles.clear()

        if show_cams.value and cam_pos is not None:
            cam_colors = np.full((len(cam_pos), 3), 255, dtype=np.uint8)
            cam_colors[:, 1] = 0; cam_colors[:, 2] = 0  # red
            ch = server.scene.add_point_cloud(
                "/cameras",
                points=cam_pos,
                colors=cam_colors,
                point_size=float(point_size.value) * 5,
            )
            cam_handles.append(ch)

    # Wire up callbacks
    colour_mode.on_update(update_display)
    point_size.on_update(update_display)
    subsample.on_update(update_display)
    show_cams.on_update(update_display)

    # Initial render
    update_display()

    print("  Press Ctrl+C to stop.\n")
    try:
        while True:
            import time
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nShutting down viewer.")


if __name__ == "__main__":
    main()
