#!/bin/bash
# Pull results from RunPod workspace
LOCAL="$(cd "$(dirname "$0")" && pwd)/outputs"
RUN="${1:-}"

[[ -n "$RUN" ]] && REMOTE="runpod:/workspace/outputs/$RUN" && DST="$LOCAL/$RUN" \
                || REMOTE="runpod:/workspace/outputs" && DST="$LOCAL"

mkdir -p "$DST"

rsync -az --progress --no-perms --no-owner --no-group \
  --include='*/' --include='*.json' --include='*.ply' --include='*.las' \
  --include='*.png' --include='*.npy' --include='*.yaml' --include='*.txt' \
  --exclude='*.pt' --exclude='checkpoints/' \
  "$REMOTE/" "$DST/"

STATUS=$?
[[ $STATUS -eq 0 || $STATUS -eq 23 ]] && echo "✓ Pulled to $DST" || echo "✗ Failed (exit $STATUS)"
