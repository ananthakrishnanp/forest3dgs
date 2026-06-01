#!/usr/bin/env python3
"""
ply2splat.py  —  Convert gaussian-splatting .ply → .splat (web-viewer format)

The .splat format (from antimatter15/splat) is a compact binary format that
web viewers can load directly. Each Gaussian is stored as 32 bytes:
    x,y,z  (3×float32 = 12 bytes)
    scale_0,1,2 (3×float32 compressed to 3×uint8 = 3 bytes, via log-scale)
    r,g,b,a (4×uint8 = 4 bytes)
    rot qw,qx,qy,qz (4×uint8 = 4 bytes, normalised)
    (total 32 bytes per Gaussian, padded)

Usage:
    python3 ply2splat.py input.ply output.splat
    python3 ply2splat.py /workspace/outputs/tree01/point_cloud/iteration_30000/point_cloud.ply \
                         /workspace/viewers/splat-viewer/scene.splat
"""
import sys
import struct
import numpy as np
from pathlib import Path


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def convert_ply_to_splat(ply_path: str, splat_path: str, sort_by_scale: bool = True):
    from plyfile import PlyData

    print(f"Reading {ply_path} ...")
    plydata = PlyData.read(ply_path)
    v = plydata['vertex']
    n = len(v)
    print(f"  Gaussians: {n:,}")

    # Position
    x = v['x'].astype(np.float32)
    y = v['y'].astype(np.float32)
    z = v['z'].astype(np.float32)

    # Colour from SH DC band
    SH_C0 = 0.28209479177387814
    r = np.clip((v['f_dc_0'] * SH_C0 + 0.5) * 255, 0, 255).astype(np.uint8)
    g = np.clip((v['f_dc_1'] * SH_C0 + 0.5) * 255, 0, 255).astype(np.uint8)
    b = np.clip((v['f_dc_2'] * SH_C0 + 0.5) * 255, 0, 255).astype(np.uint8)

    # Opacity (stored as logit in PLY, need sigmoid)
    opacity_raw = v['opacity'].astype(np.float32)
    a = np.clip(sigmoid(opacity_raw) * 255, 0, 255).astype(np.uint8)

    # Scale (stored as log-scale in PLY)
    s0 = np.exp(v['scale_0'].astype(np.float32))
    s1 = np.exp(v['scale_1'].astype(np.float32))
    s2 = np.exp(v['scale_2'].astype(np.float32))

    # Rotation quaternion (stored as raw in PLY)
    rot0 = v['rot_0'].astype(np.float32)
    rot1 = v['rot_1'].astype(np.float32)
    rot2 = v['rot_2'].astype(np.float32)
    rot3 = v['rot_3'].astype(np.float32)
    # Normalise
    qnorm = np.sqrt(rot0**2 + rot1**2 + rot2**2 + rot3**2) + 1e-12
    rot0 /= qnorm; rot1 /= qnorm; rot2 /= qnorm; rot3 /= qnorm

    # Sort by scale (largest first — helps with rendering)
    if sort_by_scale:
        scale_max = np.maximum(s0, np.maximum(s1, s2))
        order = np.argsort(-scale_max)
        x, y, z = x[order], y[order], z[order]
        s0, s1, s2 = s0[order], s1[order], s2[order]
        r, g, b, a = r[order], g[order], b[order], a[order]
        rot0, rot1, rot2, rot3 = rot0[order], rot1[order], rot2[order], rot3[order]

    # Write .splat (32 bytes per Gaussian)
    # Layout: [x:f32, y:f32, z:f32, s0:f32, s1:f32, s2:f32,
    #          r:u8, g:u8, b:u8, a:u8,
    #          rot0:u8, rot1:u8, rot2:u8, rot3:u8]  (but antimatter15 uses a
    # slightly different layout — let me use the standard .splat format)
    #
    # antimatter15 .splat format (32 bytes):
    #   position: 3 x float32 (12 bytes)
    #   scale:    3 x float32 (12 bytes)
    #   colour:   4 x uint8   (4 bytes)  [RGBA]
    #   rotation: 4 x uint8   (4 bytes)  [normalised quat → 0..255 mapping]

    # Quaternion → uint8 (map [-1,1] → [0,255])
    rot0_u8 = np.clip((rot0 * 128 + 128), 0, 255).astype(np.uint8)
    rot1_u8 = np.clip((rot1 * 128 + 128), 0, 255).astype(np.uint8)
    rot2_u8 = np.clip((rot2 * 128 + 128), 0, 255).astype(np.uint8)
    rot3_u8 = np.clip((rot3 * 128 + 128), 0, 255).astype(np.uint8)

    print(f"Writing {splat_path} ...")
    with open(splat_path, 'wb') as f:
        for i in range(n):
            f.write(struct.pack('<fff', x[i], y[i], z[i]))           # 12 bytes
            f.write(struct.pack('<fff', s0[i], s1[i], s2[i]))        # 12 bytes
            f.write(struct.pack('BBBB', r[i], g[i], b[i], a[i]))    # 4 bytes
            f.write(struct.pack('BBBB', rot0_u8[i], rot1_u8[i],
                                        rot2_u8[i], rot3_u8[i]))    # 4 bytes

    size_mb = Path(splat_path).stat().st_size / 1e6
    print(f"  Output: {splat_path}  ({size_mb:.1f} MB)")
    print(f"  {n:,} Gaussians × 32 bytes = {n*32/1e6:.1f} MB")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python3 ply2splat.py <input.ply> <output.splat>")
        sys.exit(1)
    convert_ply_to_splat(sys.argv[1], sys.argv[2])
