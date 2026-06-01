#!/bin/bash
# Sync Forest 3DGS to RunPod.
#
# CODE  → git push / pull  (use this for code changes)
# DATA  → rsync            (images, masks — too large for git)
#
# Usage:
#   bash sync_to_runpod.sh                           # code only (git pull on RunPod)
#   bash sync_to_runpod.sh --with-data tree01_prepared  # also rsync a data dir
#   bash sync_to_runpod.sh --dry-run                 # preview without transferring

set -e

LOCAL="$(cd "$(dirname "$0")" && pwd)"

DRY=""
DATA_DIR=""

for arg in "$@"; do
    case "$arg" in
        --dry-run)      DRY="--dry-run"; echo "DRY RUN" ;;
        --with-data=*)  DATA_DIR="${arg#*=}" ;;
        --with-data)    shift; DATA_DIR="${1:-}" ;;
    esac
done

# ── Step 1: push local commits, then pull on RunPod ──────────────────────────
echo "=== Code sync via git ==="
git push origin main
echo "  ✓ Pushed to GitHub"

ssh runpod "cd /workspace/forest_3dgs && git pull origin main"
echo "  ✓ RunPod pulled latest"

# ── Step 2 (optional): rsync a data directory ────────────────────────────────
# Uses a dedicated SSH command with keepalive + partial-resume so large
# transfers (hundreds of MBs of PNGs) don't drop midway.
if [ -n "$DATA_DIR" ]; then
    SRC="$LOCAL/data/$DATA_DIR"
    DST="runpod:/workspace/data/$DATA_DIR"

    if [ ! -d "$SRC" ]; then
        echo "ERROR: data directory not found: $SRC" >&2
        exit 1
    fi

    TOTAL=$(find "$SRC" -type f | wc -l | tr -d ' ')
    SIZE=$(du -sh "$SRC" | cut -f1)
    echo ""
    echo "=== Data sync via rsync ==="
    echo "  $SRC  ($TOTAL files, $SIZE)  →  RunPod"

    # -e: bypass ControlMaster socket (avoids dropped-connection bugs)
    # --partial: resume interrupted file transfers
    # --timeout: abort if no data for 60s
    rsync -az --progress \
        --no-perms --no-owner --no-group \
        --partial --timeout=60 \
        --exclude '.DS_Store' --exclude '__pycache__' \
        -e "ssh -o ControlMaster=no \
                -o ServerAliveInterval=15 \
                -o ServerAliveCountMax=8 \
" \
        "$SRC/" "runpod:/workspace/data/$DATA_DIR/" \
        $DRY
    STATUS=$?
    # exit 23 = chown warnings on RunPod NFS — files transferred fine
    [[ $STATUS -eq 0 || $STATUS -eq 23 ]] && echo "  ✓ Data synced" || { echo "  ✗ rsync failed ($STATUS)"; exit 1; }
fi

echo ""
echo "RunPod is ready. SSH in with:"
echo "  ssh runpod"
echo "  cd /workspace/forest_3dgs"
