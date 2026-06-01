#!/bin/bash
# =============================================================================
# setup_runpod.sh  —  Forest 3DGS RunPod environment setup
#
# Run this ONCE on a fresh RunPod GPU instance before anything else.
# Assumes: Ubuntu 22.04/24.04, CUDA ≥ 11.8, Python 3.10+, pip available.
#
# Usage:
#   bash scripts/setup_runpod.sh
#   bash scripts/setup_runpod.sh --skip-colmap      # if COLMAP already installed
#   bash scripts/setup_runpod.sh --skip-gsplat      # if gaussian-splatting built
# =============================================================================
set -e

WORKSPACE="/workspace"
GSPLAT_DIR="$WORKSPACE/gaussian-splatting"
FOREST_DIR="$WORKSPACE/forest_3dgs"

SKIP_COLMAP=false
SKIP_GSPLAT=false
for arg in "$@"; do
    [[ "$arg" == "--skip-colmap" ]] && SKIP_COLMAP=true
    [[ "$arg" == "--skip-gsplat" ]] && SKIP_GSPLAT=true
done

echo "============================================================"
echo "  Forest 3DGS — RunPod Setup"
echo "  Workspace : $WORKSPACE"
echo "  $(date)"
echo "============================================================"

# ── 0. System packages ───────────────────────────────────────────────────────
echo "[0/5] System packages ..."
apt-get update -qq
apt-get install -y -qq \
    git wget curl unzip \
    libglew-dev libglfw3-dev libgomp1 \
    ffmpeg libfreeimage-dev \
    build-essential cmake ninja-build \
    python3-dev python3-pip 2>/dev/null || true

# Ubuntu 24.04 enforces PEP 668 — must pass --break-system-packages
# (safe in a container where we own the whole environment)
PIP="pip install -q --break-system-packages"
pip install -q --upgrade pip --break-system-packages

# ── 1. COLMAP ────────────────────────────────────────────────────────────────
if [ "$SKIP_COLMAP" = false ]; then
    # CUDA paths (RunPod puts nvcc at /usr/local/cuda-12.8)
    export PATH="/usr/local/cuda-12.8/bin:/usr/local/cuda/bin:$PATH"
    export LD_LIBRARY_PATH="/usr/local/cuda-12.8/lib64:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
    NVCC="$(command -v nvcc 2>/dev/null || echo /usr/local/cuda-12.8/bin/nvcc)"

    # Detect actual GPU + compute capability — works for RTX 4090 (sm_89),
    # RTX 5090 / RTX PRO 6000 Blackwell (sm_120), or anything else NVIDIA.
    GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || echo 'unknown GPU')"
    CUDA_ARCH="$(python3 -c "import torch; print(torch.cuda.get_device_properties(0).major * 10 + torch.cuda.get_device_properties(0).minor)" 2>/dev/null || echo 89)"
    echo "[1/5] Building COLMAP 3.9.1 with CUDA"
    echo "  GPU:       $GPU_NAME"
    echo "  CUDA arch: sm_$CUDA_ARCH"
    echo "  nvcc:      $("$NVCC" --version 2>&1 | grep release | head -1)"

    if colmap help 2>&1 | grep -qi 'with cuda'; then
        echo "  GPU COLMAP already installed — skipping build."
    else
        apt-get install -y -qq \
            libboost-all-dev libeigen3-dev libsqlite3-dev \
            libfreeimage-dev libflann-dev \
            libmetis-dev libgoogle-glog-dev libgflags-dev \
            libatlas-base-dev libsuitesparse-dev libceres-dev \
            liblz4-dev libglew-dev 2>/dev/null || true

        cd "$WORKSPACE"
        rm -rf colmap_src
        git clone https://github.com/colmap/colmap.git colmap_src \
            --depth 1 --branch 3.9.1 -q

        # Patch GCC 13/14 missing headers (Ubuntu 24.04 compatibility)
        if ! grep -q '#include <memory>' colmap_src/src/colmap/mvs/workspace.h; then
            sed -i '/#pragma once/a #include <memory>' \
                colmap_src/src/colmap/mvs/workspace.h
        fi
        if ! grep -q '#include <memory>' colmap_src/src/colmap/image/line.cc; then
            sed -i '1s/^/#include <memory>\n/' \
                colmap_src/src/colmap/image/line.cc
        fi

        cd colmap_src && mkdir build && cd build
        cmake .. -GNinja \
            -DCMAKE_BUILD_TYPE=Release \
            -DCUDA_ENABLED=ON \
            -DGUI_ENABLED=OFF \
            -DTESTS_ENABLED=OFF \
            -DCGAL_ENABLED=OFF \
            -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
            -DCMAKE_CUDA_COMPILER="$NVCC" \
            -DCMAKE_DISABLE_FIND_PACKAGE_OpenImageIO=TRUE \
            > /dev/null
        ninja -j$(nproc)
        ninja install
        cd "$WORKSPACE" && rm -rf colmap_src
        echo "  COLMAP GPU build done: $(colmap help 2>&1 | head -1)"
    fi
else
    echo "[1/5] Skipping COLMAP (--skip-colmap)"
fi

# ── 2. Original Gaussian Splatting ───────────────────────────────────────────
if [ "$SKIP_GSPLAT" = false ]; then
    echo "[2/5] Cloning gaussian-splatting ..."
    if [ -d "$GSPLAT_DIR" ]; then
        echo "  Already exists at $GSPLAT_DIR — pulling latest ..."
        cd "$GSPLAT_DIR" && git pull -q
    else
        cd "$WORKSPACE"
        git clone https://github.com/graphdeco-inria/gaussian-splatting \
            --recursive --depth 1 -q gaussian-splatting
    fi

    echo "  Installing gaussian-splatting Python deps ..."
    cd "$GSPLAT_DIR"
    $PIP plyfile tqdm imageio scipy matplotlib Pillow

    echo "  Patching diff-gaussian-rasterization for CUDA 12.8 / C++17 ..."
    # CUDA 12.8 no longer implicitly includes <cstdint> — add it to affected headers
    for f in cuda_rasterizer/rasterizer_impl.h cuda_rasterizer/forward.h cuda_rasterizer/backward.h; do
        if ! grep -q '<cstdint>' "submodules/diff-gaussian-rasterization/$f" 2>/dev/null; then
            sed -i '/#pragma once/a #include <cstdint>' \
                "submodules/diff-gaussian-rasterization/$f" 2>/dev/null || \
            sed -i '1s/^/#include <cstdint>\n/' \
                "submodules/diff-gaussian-rasterization/$f"
        fi
    done

    echo "  Building diff-gaussian-rasterization (CUDA) — this takes ~5 min ..."
    # --no-build-isolation lets the build see the system-installed torch
    $PIP --no-build-isolation submodules/diff-gaussian-rasterization

    echo "  Building simple-knn ..."
    $PIP --no-build-isolation submodules/simple-knn

    echo "  gaussian-splatting ready."
else
    echo "[2/5] Skipping gaussian-splatting (--skip-gsplat)"
fi

# ── 2b. COLMAP vocabulary tree (for loop detection in sequential matching) ──
VOCAB_TREE="$WORKSPACE/vocab_tree_flickr100K_words256K.bin"
if [ ! -f "$VOCAB_TREE" ]; then
    echo "  Downloading COLMAP vocabulary tree (~65 MB) ..."
    wget -q --show-progress -O "$VOCAB_TREE" \
        "https://demuc.de/colmap/vocab_tree_flickr100K_words256K.bin" || \
        echo "  ⚠ Download failed — loop detection will be disabled in COLMAP"
else
    echo "  Vocabulary tree already downloaded."
fi

# ── 3. Forest 3DGS Python dependencies ──────────────────────────────────────
echo "[3/5] Installing forest_3dgs Python deps ..."

# Assert the base-image torch is compatible BEFORE installing anything else.
# (requirements.txt no longer lists torch/torchvision precisely to avoid the
#  2 GB re-download that --ignore-installed used to trigger.)
python3 - <<'PY' || { echo "  ERROR: torch < 2.0 or >= 2.9 — base image incompatible"; exit 1; }
import sys
try:
    import torch, torchvision
except ImportError as e:
    sys.exit(f"  ERROR: torch/torchvision missing from base image: {e}")
tv = tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2])
vv = tuple(int(x) for x in torchvision.__version__.split('+')[0].split('.')[:2])
if not ((2, 0) <= tv < (2, 9)):
    sys.exit(f"  ERROR: torch {torch.__version__} outside supported range [2.0, 2.9)")
if not ((0, 15) <= vv < (0, 24)):
    sys.exit(f"  ERROR: torchvision {torchvision.__version__} outside supported range [0.15, 0.24)")
print(f"  base image OK — torch {torch.__version__} · torchvision {torchvision.__version__}")
PY

if [ -f "$FOREST_DIR/requirements.txt" ]; then
    # blinker is debian-installed on RunPod base image; pip can't uninstall
    # it cleanly, so we pre-replace it before the bulk install.
    pip install --break-system-packages --ignore-installed -q blinker 2>/dev/null || true
    # NB: no --ignore-installed on the main install. Pip will skip packages
    # already at the required version (including base-image wheels).
    $PIP -r "$FOREST_DIR/requirements.txt"
else
    $PIP numpy scipy Pillow tqdm plyfile opencv-python-headless
fi

# ── 4. Verify GPU ─────────────────────────────────────────────────────────────
echo "[4/5] GPU check ..."
python3 -c "
import torch
print(f'  PyTorch : {torch.__version__}')
print(f'  CUDA    : {torch.version.cuda}')
print(f'  Device  : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU only\"}')
print(f'  VRAM    : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB' if torch.cuda.is_available() else '')
"

# ── 5. Print next steps ──────────────────────────────────────────────────────
echo "[5/5] Setup complete!"
echo ""
echo "Next steps:"
echo "  # From your LOCAL machine:"
echo "  bash sync_to_runpod.sh --with-data tree01_prepared"
echo ""
echo "  # Then on RunPod:"
echo "  bash /workspace/forest_3dgs/scripts/run_tree01_runpod.sh tree01_prepared"
echo ""
echo "  # Or run steps individually:"
echo "  bash /workspace/forest_3dgs/scripts/run_colmap.sh \\"
echo "       /workspace/data/tree01_prepared \\"
echo "       /workspace/outputs/tree01"
