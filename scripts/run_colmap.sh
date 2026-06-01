#!/bin/bash
# =============================================================================
# run_colmap.sh  —  Structure-from-Motion for UE5 orbital captures
#
# Runs the full COLMAP pipeline on a folder of prepared images and produces
# a sparse 3D reconstruction that gaussian-splatting can consume directly.
#
# Usage:
#   bash scripts/run_colmap.sh <data_dir> [output_dir]
#
# Arguments:
#   data_dir    Directory containing an "images/" subfolder (from prepare_ue_data.py)
#   output_dir  Where to store COLMAP results. Default: <data_dir>
#
# Output layout (compatible with original gaussian-splatting):
#   <data_dir>/
#     images/         <- your prepared images (unchanged)
#     sparse/0/
#       cameras.bin
#       images.bin
#       points3D.bin
#     sparse/0/txt/
#       cameras.txt   <- human-readable copy
#       images.txt
#       points3D.txt
#     database.db     <- COLMAP feature database
# =============================================================================
set -e

DATA_DIR="${1:?Usage: bash run_colmap.sh <data_dir> [--fast] [output_dir]}"
DATA_DIR="$(realpath "$DATA_DIR")"
shift

# ── COLMAP feature-extraction profile ───────────────────────────────────────
# DEFAULT = "aggressive": full-res SIFT (4096 px), 16k features/image, low
# peak/edge thresholds, exhaustive matcher, permissive mapper.
# Validated on eucalyptus_03 — produced 22k sparse points (×2 vs default) and
# trained to PSNR 32 at 30k iters. Use for any low-texture / synthetic scene.
#
# --fast opts out to COLMAP's stock defaults: faster but produces ~half the
# sparse points. Only use when you've already got good captures and just
# need a quick sanity-check reconstruction.
FAST=0
for arg in "$@"; do
    case "$arg" in
        --fast)        FAST=1; shift ;;
        --aggressive)  FAST=0; shift ;;  # legacy alias — aggressive is default now
    esac
done

if [ "$FAST" -eq 1 ]; then
    SIFT_MAX_IMAGE_SIZE=3200
    SIFT_MAX_FEATURES=8192
    SIFT_PEAK_THRESH=0.0066    # COLMAP stock
    SIFT_EDGE_THRESH=10        # COLMAP stock
    MAPPER_MIN_MATCHES=15
    MAPPER_INIT_MIN_TRI_ANGLE=2
    FORCE_EXHAUSTIVE=0
    echo "→ FAST mode: COLMAP stock SIFT, sequential matcher"
else
    SIFT_MAX_IMAGE_SIZE=4096
    SIFT_MAX_FEATURES=16384
    SIFT_PEAK_THRESH=0.001
    SIFT_EDGE_THRESH=20
    MAPPER_MIN_MATCHES=8
    MAPPER_INIT_MIN_TRI_ANGLE=1
    FORCE_EXHAUSTIVE=1
    echo "★ AGGRESSIVE (default): full-res 4k SIFT, 16k features, exhaustive matcher"
fi

IMAGES_DIR="$DATA_DIR/images"
SPARSE_DIR="$DATA_DIR/sparse"
DB="$DATA_DIR/database.db"

if [ ! -d "$IMAGES_DIR" ]; then
    echo "ERROR: images/ directory not found in $DATA_DIR" >&2
    echo "Run prepare_ue_data.py first." >&2
    exit 1
fi

N_IMAGES=$(ls "$IMAGES_DIR"/*.png 2>/dev/null | wc -l)
echo "============================================================"
echo "  COLMAP — Structure from Motion"
echo "  Data    : $DATA_DIR"
echo "  Images  : $N_IMAGES"
echo "  $(date)"
echo "============================================================"

# ── Step 1: Feature extraction ───────────────────────────────────────────────
echo ""
echo "[1/4] Feature extraction (SIFT) ..."

# Detect whether this COLMAP was compiled with CUDA
COLMAP_HAS_CUDA=0
colmap help 2>&1 | grep -qi 'with cuda' && COLMAP_HAS_CUDA=1
GPU_FLAG=$COLMAP_HAS_CUDA
echo "  COLMAP CUDA: $([[ $COLMAP_HAS_CUDA -eq 1 ]] && echo yes || echo no)"

colmap feature_extractor \
    --database_path "$DB" \
    --image_path    "$IMAGES_DIR" \
    --ImageReader.single_camera 1 \
    --ImageReader.camera_model OPENCV \
    --SiftExtraction.use_gpu $GPU_FLAG \
    --SiftExtraction.num_threads -1 \
    --SiftExtraction.max_image_size "$SIFT_MAX_IMAGE_SIZE" \
    --SiftExtraction.max_num_features "$SIFT_MAX_FEATURES" \
    --SiftExtraction.peak_threshold "$SIFT_PEAK_THRESH" \
    --SiftExtraction.edge_threshold "$SIFT_EDGE_THRESH"

echo "  Feature extraction complete."

# ── Step 2: Feature matching ─────────────────────────────────────────────────
echo ""
echo "[2/4] Feature matching ..."

# For ordered orbital captures (sequential numbering), sequential_matcher
# is much faster than exhaustive and works very well.
# Overlap of 20 means each frame is matched with the 20 nearest in sequence.
if [ "$N_IMAGES" -le 150 ] || [ "$FORCE_EXHAUSTIVE" -eq 1 ]; then
    echo "  Using exhaustive_matcher ($N_IMAGES images) ..."
    colmap exhaustive_matcher \
        --database_path "$DB" \
        --SiftMatching.use_gpu $GPU_FLAG \
        --SiftMatching.num_threads -1
else
    # Loop detection (cross-orbit matching) materially improves PSNR for
    # orbital captures — keep it ON. We download the vocab tree on demand
    # and verify it's the real ~112 MB binary before using.
    : "${WORKSPACE:=/workspace}"   # default if env var unset
    VOCAB_TREE="$WORKSPACE/vocab_tree_flickr100K_words256K.bin"
    VOCAB_URL="https://demuc.de/colmap/vocab_tree_flickr100K_words256K.bin"
    VOCAB_MIN_BYTES=100000000      # ~112 MB; reject partial/corrupt downloads

    needs_download=1
    if [ -s "$VOCAB_TREE" ]; then
        sz=$(stat -c%s "$VOCAB_TREE" 2>/dev/null || stat -f%z "$VOCAB_TREE" 2>/dev/null || echo 0)
        if [ "$sz" -ge "$VOCAB_MIN_BYTES" ]; then
            needs_download=0
            echo "  Vocab tree present at $VOCAB_TREE ($((sz/1024/1024)) MB)"
        else
            echo "  Vocab tree at $VOCAB_TREE is too small (corrupt?) — re-downloading"
            rm -f "$VOCAB_TREE"
        fi
    fi

    if [ "$needs_download" = "1" ]; then
        echo "  Downloading vocabulary tree from $VOCAB_URL ..."
        wget -q --show-progress -O "$VOCAB_TREE" "$VOCAB_URL" || {
            echo "  ERROR: vocab tree download failed; aborting (loop detection is required for orbital scenes)" >&2
            rm -f "$VOCAB_TREE"
            exit 1
        }
        sz=$(stat -c%s "$VOCAB_TREE" 2>/dev/null || stat -f%z "$VOCAB_TREE" 2>/dev/null || echo 0)
        if [ "$sz" -lt "$VOCAB_MIN_BYTES" ]; then
            echo "  ERROR: downloaded vocab tree is only $sz bytes (expected ≥$VOCAB_MIN_BYTES); aborting" >&2
            rm -f "$VOCAB_TREE"
            exit 1
        fi
    fi

    echo "  Using sequential_matcher ($N_IMAGES images, overlap=30, loop detection ON) ..."
    colmap sequential_matcher \
        --database_path "$DB" \
        --SequentialMatching.overlap 30 \
        --SequentialMatching.loop_detection 1 \
        --SequentialMatching.loop_detection_num_images 50 \
        --SequentialMatching.vocab_tree_path "$VOCAB_TREE" \
        --SiftMatching.use_gpu $GPU_FLAG \
        --SiftMatching.num_threads -1
fi

echo "  Matching complete."

# ── Step 3: Sparse reconstruction (mapper) ───────────────────────────────────
echo ""
echo "[3/4] Sparse reconstruction (mapper) ..."
mkdir -p "$SPARSE_DIR"

colmap mapper \
    --database_path "$DB" \
    --image_path    "$IMAGES_DIR" \
    --output_path   "$SPARSE_DIR" \
    --Mapper.num_threads -1 \
    --Mapper.init_min_tri_angle "$MAPPER_INIT_MIN_TRI_ANGLE" \
    --Mapper.init_max_forward_motion 1.0 \
    --Mapper.multiple_models 1 \
    --Mapper.ba_global_max_num_iterations 50 \
    --Mapper.ba_global_max_refinements 3 \
    --Mapper.extract_colors 1 \
    --Mapper.min_num_matches "$MAPPER_MIN_MATCHES" \
    --Mapper.abs_pose_min_num_inliers "$MAPPER_MIN_MATCHES"

# Pick the largest reconstruction if multiple models were produced
RECON_DIR=""
BEST_COUNT=0
for candidate in "$SPARSE_DIR"/*/; do
    [ -f "$candidate/images.bin" ] || continue
    cnt=$(python3 -c "
import struct
with open('${candidate}images.bin','rb') as f:
    print(struct.unpack('<Q', f.read(8))[0])
" 2>/dev/null || echo 0)
    echo "  Model $(basename $candidate): $cnt registered images"
    if [ "$cnt" -gt "$BEST_COUNT" ]; then
        BEST_COUNT=$cnt
        RECON_DIR="$candidate"
    fi
done

if [ -z "$RECON_DIR" ] || [ "$BEST_COUNT" -lt 2 ]; then
    echo "ERROR: mapper produced no usable reconstruction." >&2
    echo "Tips:" >&2
    echo "  - Ensure images have enough visual overlap" >&2
    echo "  - For synthetic/UE renders, try lower init_min_tri_angle" >&2
    exit 1
fi

# If the best model is not 0/, move it there (downstream expects sparse/0/)
if [ "$(basename $RECON_DIR)" != "0" ]; then
    echo "  Moving best model ($(basename $RECON_DIR)) to sparse/0/ ..."
    rm -rf "$SPARSE_DIR/0"
    mv "$RECON_DIR" "$SPARSE_DIR/0"
fi
RECON_DIR="$SPARSE_DIR/0"

N_CAMS=$(grep -c "^[0-9]" "$RECON_DIR/images.bin" 2>/dev/null || \
         python3 -c "
import struct, sys
with open('$RECON_DIR/images.bin','rb') as f:
    n = struct.unpack('<Q', f.read(8))[0]
print(n)
" 2>/dev/null || echo "?")
echo "  Registered cameras: $N_CAMS / $N_IMAGES"

# ── Step 4: Export to TXT (human-readable + used by lift_tree01.py) ──────────
echo ""
echo "[4/4] Exporting to TXT format ..."
TXT_DIR="$RECON_DIR/txt"
mkdir -p "$TXT_DIR"

colmap model_converter \
    --input_path  "$RECON_DIR" \
    --output_path "$TXT_DIR" \
    --output_type TXT

# ── Summary ──────────────────────────────────────────────────────────────────
echo ""
echo "============================================================"
echo "  COLMAP complete!"
echo "  Sparse model  : $RECON_DIR"
echo "  TXT export    : $TXT_DIR"
echo ""
echo "Verify the reconstruction (optional, needs display):"
echo "  colmap gui --database_path $DB --image_path $IMAGES_DIR"
echo ""
echo "Next step (gaussian-splatting training):"
echo "  cd /workspace/gaussian-splatting"
echo "  python3 train.py \\"
echo "      -s $DATA_DIR \\"
echo "      -m /workspace/outputs/tree01 \\"
echo "      --iterations 30000 \\"
echo "      --eval"
echo "============================================================"
