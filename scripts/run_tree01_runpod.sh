#!/bin/bash
# =============================================================================
# run_tree01_runpod.sh  —  End-to-end Forest 3DGS pipeline on RunPod
#
# Runs all five stages in sequence:
#   1. COLMAP   — camera pose estimation from images
#   2. Train    — Gaussian Splatting (original graphdeco-inria repo)
#   3. Lift     — semantic label transfer from 2D masks → 3D Gaussians
#   4. Export   — labelled PLY + optional LAS
#   5. Evaluate — mIoU, Chamfer, Boundary-F1
#
# Usage:
#   # Default (all steps):
#   bash scripts/run_tree01_runpod.sh tree01_prepared
#
#   # Skip COLMAP if already done:
#   bash scripts/run_tree01_runpod.sh tree01_prepared --skip-colmap
#
#   # Skip training (use a pre-trained checkpoint):
#   bash scripts/run_tree01_runpod.sh tree01_prepared --skip-train --model-iter 30000
#
#   # Skip to just label lifting:
#   bash scripts/run_tree01_runpod.sh tree01_prepared --skip-colmap --skip-train
#
# Environment expected:
#   /workspace/forest_3dgs/        <- your code (from sync_to_runpod.sh)
#   /workspace/data/<dataset>/     <- prepared images + masks
#   /workspace/gaussian-splatting/ <- original 3DGS repo
#   /workspace/outputs/<dataset>/  <- results go here
# =============================================================================
set -e

# ── Arguments ────────────────────────────────────────────────────────────────
DATASET="${1:?Usage: bash run_tree01_runpod.sh <dataset_name> [flags]}"
shift

SKIP_COLMAP=false
SKIP_TRAIN=false
SKIP_LIFT=false
SKIP_EVAL=false
MODEL_ITER=30000
ITERATIONS=30000
DEVICE="cuda"

for arg in "$@"; do
    case "$arg" in
        --skip-colmap) SKIP_COLMAP=true ;;
        --skip-train)  SKIP_TRAIN=true  ;;
        --skip-lift)   SKIP_LIFT=true   ;;
        --skip-eval)   SKIP_EVAL=true   ;;
        --model-iter=*) MODEL_ITER="${arg#*=}" ;;
        --iterations=*) ITERATIONS="${arg#*=}" ;;
        --cpu)          DEVICE="cpu"    ;;
    esac
done

# ── Paths ─────────────────────────────────────────────────────────────────────
WORKSPACE="/workspace"
FOREST_DIR="$WORKSPACE/forest_3dgs"
GSPLAT_DIR="$WORKSPACE/gaussian-splatting"
DATA_DIR="$WORKSPACE/data/$DATASET"
OUTPUT_DIR="$WORKSPACE/outputs/$DATASET"
MODEL_DIR="$OUTPUT_DIR/model"
LOG_FILE="$OUTPUT_DIR/pipeline.log"

mkdir -p "$OUTPUT_DIR"

echo "============================================================" | tee "$LOG_FILE"
echo "  Forest 3DGS — Tree01 Pipeline on RunPod" | tee -a "$LOG_FILE"
echo "  Dataset   : $DATASET" | tee -a "$LOG_FILE"
echo "  Data      : $DATA_DIR" | tee -a "$LOG_FILE"
echo "  Output    : $OUTPUT_DIR" | tee -a "$LOG_FILE"
echo "  Iterations: $ITERATIONS" | tee -a "$LOG_FILE"
echo "  $(date)" | tee -a "$LOG_FILE"
echo "============================================================" | tee -a "$LOG_FILE"

# ── Sanity checks ─────────────────────────────────────────────────────────────
if [ ! -d "$DATA_DIR/images" ]; then
    echo "ERROR: $DATA_DIR/images not found." >&2
    echo "Did you run sync_to_runpod.sh --with-data $DATASET ?" >&2
    exit 1
fi

# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 1: COLMAP
# ═══════════════════════════════════════════════════════════════════════════════
if [ "$SKIP_COLMAP" = false ]; then
    echo "" | tee -a "$LOG_FILE"
    echo "━━━ STAGE 1/5: COLMAP ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" | tee -a "$LOG_FILE"
    T0=$SECONDS

    bash "$FOREST_DIR/scripts/run_colmap.sh" "$DATA_DIR" 2>&1 | tee -a "$LOG_FILE"

    echo "  COLMAP time: $((SECONDS - T0))s" | tee -a "$LOG_FILE"
else
    echo "" | tee -a "$LOG_FILE"
    echo "━━━ STAGE 1/5: COLMAP (skipped) ━━━━━━━━━━━━━━━━━━━━━━━━━━━" | tee -a "$LOG_FILE"
fi

# Verify COLMAP output exists
if [ ! -d "$DATA_DIR/sparse/0" ]; then
    echo "ERROR: COLMAP sparse/0 not found in $DATA_DIR" >&2
    echo "Run with COLMAP enabled or check the COLMAP log." >&2
    exit 1
fi

# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 2: Gaussian Splatting Training
# ═══════════════════════════════════════════════════════════════════════════════
if [ "$SKIP_TRAIN" = false ]; then
    echo "" | tee -a "$LOG_FILE"
    echo "━━━ STAGE 2/5: Gaussian Splatting Training ━━━━━━━━━━━━━━━━━" | tee -a "$LOG_FILE"
    T0=$SECONDS

    cd "$GSPLAT_DIR"
    python3 train.py \
        -s "$DATA_DIR" \
        -m "$MODEL_DIR" \
        --iterations "$ITERATIONS" \
        --densify_from_iter 500 \
        --densify_until_iter 15000 \
        --densification_interval 100 \
        --opacity_reset_interval 3000 \
        --densify_grad_threshold 0.0002 \
        --lambda_dssim 0.2 \
        --sh_degree 3 \
        --eval \
        2>&1 | tee -a "$LOG_FILE"

    PLY="$MODEL_DIR/point_cloud/iteration_${ITERATIONS}/point_cloud.ply"
    if [ ! -f "$PLY" ]; then
        echo "ERROR: Expected PLY not found: $PLY" >&2
        exit 1
    fi
    echo "  Trained model : $PLY" | tee -a "$LOG_FILE"
    echo "  Training time : $((SECONDS - T0))s" | tee -a "$LOG_FILE"
else
    echo "" | tee -a "$LOG_FILE"
    echo "━━━ STAGE 2/5: Training (skipped) ━━━━━━━━━━━━━━━━━━━━━━━━━" | tee -a "$LOG_FILE"
fi

PLY="$MODEL_DIR/point_cloud/iteration_${MODEL_ITER}/point_cloud.ply"
if [ ! -f "$PLY" ]; then
    # Fallback: find the latest iteration
    PLY=$(ls -t "$MODEL_DIR/point_cloud/"*/point_cloud.ply 2>/dev/null | head -1)
    if [ -z "$PLY" ]; then
        echo "ERROR: No trained PLY found under $MODEL_DIR" >&2
        exit 1
    fi
fi
echo "  Using model: $PLY" | tee -a "$LOG_FILE"

# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 3: Semantic Label Lifting
# ═══════════════════════════════════════════════════════════════════════════════
if [ "$SKIP_LIFT" = false ]; then
    echo "" | tee -a "$LOG_FILE"
    echo "━━━ STAGE 3/5: Semantic Label Lifting ━━━━━━━━━━━━━━━━━━━━━━" | tee -a "$LOG_FILE"
    T0=$SECONDS

    MASKS_DIR="$DATA_DIR/masks"
    COLMAP_DIR="$DATA_DIR/sparse/0/txt"

    if [ ! -d "$MASKS_DIR" ]; then
        echo "WARNING: No masks directory found at $MASKS_DIR" | tee -a "$LOG_FILE"
        echo "  Skipping label lifting — upload masks and re-run with --skip-colmap --skip-train" | tee -a "$LOG_FILE"
    else
        python3 "$FOREST_DIR/scripts/lift_tree01.py" \
            --ply        "$PLY" \
            --colmap_dir "$COLMAP_DIR" \
            --masks_dir  "$MASKS_DIR" \
            --images_dir "$DATA_DIR/images" \
            --output_dir "$OUTPUT_DIR" \
            --device     "$DEVICE" \
            2>&1 | tee -a "$LOG_FILE"

        echo "  Label lifting time: $((SECONDS - T0))s" | tee -a "$LOG_FILE"
    fi
else
    echo "" | tee -a "$LOG_FILE"
    echo "━━━ STAGE 3/5: Lifting (skipped) ━━━━━━━━━━━━━━━━━━━━━━━━━━" | tee -a "$LOG_FILE"
fi

# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 4 & 5: combined inside lift_tree01.py (export + evaluate)
# ═══════════════════════════════════════════════════════════════════════════════

echo "" | tee -a "$LOG_FILE"
echo "━━━ Pipeline complete ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" | tee -a "$LOG_FILE"
echo "  Results  : $OUTPUT_DIR" | tee -a "$LOG_FILE"
echo "  Log      : $LOG_FILE" | tee -a "$LOG_FILE"
echo "  $(date)" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"
echo "On your LOCAL machine, retrieve results:" | tee -a "$LOG_FILE"
echo "  bash sync_from_runpod.sh $DATASET" | tee -a "$LOG_FILE"
