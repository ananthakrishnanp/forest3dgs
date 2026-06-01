#!/bin/bash
# =============================================================================
# setup_viewers.sh  —  Install 3DGS visualisation tools on RunPod
#
# Sets up three viewers (from best to simplest):
#   1. SuperSplat    — Full editor: crop, measure, export. Web-based (port 8080)
#   2. antimatter15  — Minimal single-file viewer. Zero deps (port 8081)
#   3. viser         — Python API for programmatic 3D viz (port 8082)
#
# Usage:
#   bash scripts/setup_viewers.sh [--all|--supersplat|--splat|--viser]
#   Default: --all
# =============================================================================
set -e

WORKSPACE="${WORKSPACE:-/workspace}"
VIEWERS_DIR="$WORKSPACE/viewers"
INSTALL_SUPERSPLAT=false
INSTALL_SPLAT=false
INSTALL_VISER=false

# Parse args
case "${1:---all}" in
    --all)        INSTALL_SUPERSPLAT=true; INSTALL_SPLAT=true; INSTALL_VISER=true ;;
    --supersplat) INSTALL_SUPERSPLAT=true ;;
    --splat)      INSTALL_SPLAT=true ;;
    --viser)      INSTALL_VISER=true ;;
    *) echo "Usage: $0 [--all|--supersplat|--splat|--viser]"; exit 1 ;;
esac

python3 -c "import os; os.makedirs('$VIEWERS_DIR', exist_ok=True)"

# ── 1. SuperSplat (PlayCanvas) ───────────────────────────────────────────────
# Best all-in-one editor: view, crop, measure, export
# https://github.com/playcanvas/supersplat
if [ "$INSTALL_SUPERSPLAT" = true ]; then
    echo "━━━ [1/3] SuperSplat ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    if [ -d "$VIEWERS_DIR/supersplat/dist" ]; then
        echo "  Already built — skipping."
    else
        echo "  Installing Node.js (if needed)..."
        if ! command -v node &>/dev/null; then
            curl -fsSL https://deb.nodesource.com/setup_20.x | bash - 2>/dev/null
            apt-get install -y -qq nodejs 2>/dev/null
        fi
        echo "  node $(node --version)  npm $(npm --version)"

        cd "$VIEWERS_DIR"
        echo "  Cloning SuperSplat..."
        git clone https://github.com/playcanvas/supersplat.git --depth 1 -q
        cd supersplat
        echo "  npm install (this takes ~2 min)..."
        npm install --silent 2>/dev/null
        echo "  Building..."
        npm run build --silent 2>/dev/null
        echo "  SuperSplat ready at $VIEWERS_DIR/supersplat/dist"
    fi
fi

# ── 2. antimatter15/splat (single-file viewer) ──────────────────────────────
# Lightest viewer: one HTML file, pure WebGL
# https://github.com/antimatter15/splat
if [ "$INSTALL_SPLAT" = true ]; then
    echo "━━━ [2/3] antimatter15/splat ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    SPLAT_DIR="$VIEWERS_DIR/splat-viewer"
    python3 -c "import os; os.makedirs('$SPLAT_DIR', exist_ok=True)"
    if [ -f "$SPLAT_DIR/index.html" ]; then
        echo "  Already installed — skipping."
    else
        echo "  Downloading viewer..."
        cd "$SPLAT_DIR"
        curl -sL https://raw.githubusercontent.com/antimatter15/splat/main/index.html -o index.html
        echo "  antimatter15/splat ready at $SPLAT_DIR/index.html"
    fi
fi

# ── 3. viser (Python 3D viz server) ─────────────────────────────────────────
# Research-grade: build custom 3D visualisations from Python
# https://github.com/nerfstudio-project/viser
if [ "$INSTALL_VISER" = true ]; then
    echo "━━━ [3/3] viser ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    if python3 -c "import viser" 2>/dev/null; then
        echo "  Already installed — skipping."
    else
        echo "  Installing viser..."
        pip install -q --break-system-packages viser plyfile
        echo "  viser ready"
    fi
fi

echo ""
echo "══════════════════════════════════════════════════════════════════"
echo "  Viewers installed!"
echo ""
echo "  To start SuperSplat (port 8080):"
echo "    cd $VIEWERS_DIR/supersplat/dist && python3 -m http.server 8080 &"
echo "    Then open: http://localhost:8080"
echo ""
echo "  To start antimatter15/splat (port 8081):"
echo "    cd $VIEWERS_DIR/splat-viewer && python3 -m http.server 8081 &"
echo "    Then open: http://localhost:8081"
echo ""
echo "  To start viser viewer (port 8082):"
echo "    python3 /workspace/forest_3dgs/scripts/view_gaussians.py \\"
echo "      --ply /workspace/outputs/tree01/point_cloud/iteration_30000/point_cloud.ply"
echo "══════════════════════════════════════════════════════════════════"
