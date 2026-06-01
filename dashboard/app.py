"""
Forest 3DGS Pipeline Dashboard
===============================
Streamlit dashboard matching the Next.js/shadcn dark UI for the full
eucalyptus tree 3D Gaussian Splatting pipeline.

Run:  streamlit run dashboard/app.py
"""

import json
import os
import re
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

import streamlit as st

# ═══════════════════════════════════════════════════════════════════════════════
# Page config
# ═══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Forest 3DGS Pipeline",
    page_icon="🌲",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═══════════════════════════════════════════════════════════════════════════════
# Custom CSS — dark theme with green accent to match the Next.js UI
# ═══════════════════════════════════════════════════════════════════════════════

CUSTOM_CSS = """
<style>
    /* ── Root colours ─────────────────────────────────────────── */
    :root {
        --bg:           #0f0f1a;
        --bg-card:      #16162a;
        --bg-sidebar:   #0c0c18;
        --border:       #2a2a40;
        --text:         #e8e8f0;
        --text-muted:   #8888a0;
        --primary:      #3ecf8e;
        --primary-dim:  rgba(62,207,142,0.12);
        --destructive:  #e54d4d;
        --chart-blue:   #5b8def;
        --chart-amber:  #e5a84d;
        --chart-rose:   #e54d8a;
    }

    /* ── Global ───────────────────────────────────────────────── */
    .stApp, [data-testid="stAppViewContainer"] {
        background-color: var(--bg) !important;
        color: var(--text) !important;
    }
    .stApp > header { background-color: var(--bg) !important; }
    .stMarkdown, .stText, p, span, label, .stCaption {
        color: var(--text) !important;
    }

    /* ── Sidebar ──────────────────────────────────────────────── */
    [data-testid="stSidebar"] {
        background-color: var(--bg-sidebar) !important;
        border-right: 1px solid var(--border) !important;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
        color: var(--text) !important;
    }

    /* Sidebar nav buttons — full width, left aligned */
    [data-testid="stSidebar"] .stButton > button {
        background-color: transparent !important;
        color: var(--text-muted) !important;
        border: 1px solid transparent !important;
        border-radius: 8px !important;
        text-align: left !important;
        justify-content: flex-start !important;
        padding: 0.55rem 0.75rem !important;
        font-size: 0.875rem !important;
        font-weight: 400 !important;
        transition: all 0.15s ease !important;
        width: 100% !important;
    }
    [data-testid="stSidebar"] .stButton > button:hover {
        background-color: rgba(255,255,255,0.04) !important;
        color: var(--text) !important;
        border-color: var(--border) !important;
    }

    /* ── Main content cards (st.container with border) ─────── */
    [data-testid="stVerticalBlock"] > div > div[data-testid="stExpander"],
    .stAlert, div[data-testid="metric-container"] {
        border-color: var(--border) !important;
    }

    /* ── Buttons ──────────────────────────────────────────────── */
    .stButton > button[kind="primary"],
    .stButton > button[data-testid="stBaseButton-primary"] {
        background-color: var(--primary) !important;
        color: #0f0f1a !important;
        border: none !important;
        font-weight: 600 !important;
        border-radius: 8px !important;
    }
    .stButton > button[kind="primary"]:hover,
    .stButton > button[data-testid="stBaseButton-primary"]:hover {
        background-color: #35b87d !important;
    }
    .stButton > button[kind="secondary"],
    .stButton > button:not([kind="primary"]):not([data-testid="stBaseButton-primary"]) {
        border-color: var(--border) !important;
        color: var(--text) !important;
        background-color: transparent !important;
        border-radius: 8px !important;
    }

    /* ── Inputs ───────────────────────────────────────────────── */
    .stTextInput > div > div > input,
    .stNumberInput > div > div > input,
    .stSelectbox > div > div,
    .stTextArea textarea {
        background-color: #1a1a30 !important;
        border-color: var(--border) !important;
        color: var(--text) !important;
        border-radius: 8px !important;
    }

    /* ── Metrics ──────────────────────────────────────────────── */
    [data-testid="stMetric"] {
        background-color: var(--bg-card) !important;
        border: 1px solid var(--border) !important;
        border-radius: 10px !important;
        padding: 1rem !important;
    }
    [data-testid="stMetricValue"] {
        color: var(--primary) !important;
        font-family: 'SF Mono', 'Fira Code', monospace !important;
    }
    [data-testid="stMetricLabel"] {
        color: var(--text-muted) !important;
    }

    /* ── Expander ─────────────────────────────────────────────── */
    .streamlit-expanderHeader {
        background-color: var(--bg-card) !important;
        border-color: var(--border) !important;
        border-radius: 8px !important;
        color: var(--text) !important;
    }
    .streamlit-expanderContent {
        background-color: var(--bg-card) !important;
        border-color: var(--border) !important;
    }

    /* ── Code blocks ──────────────────────────────────────────── */
    pre, code, .stCode {
        background-color: rgba(0,0,0,0.3) !important;
        border-color: var(--border) !important;
        color: var(--text) !important;
        border-radius: 8px !important;
    }

    /* ── Progress bar ─────────────────────────────────────────── */
    .stProgress > div > div {
        background-color: var(--primary) !important;
        border-radius: 4px !important;
    }
    .stProgress > div {
        background-color: rgba(255,255,255,0.08) !important;
        border-radius: 4px !important;
    }

    /* ── Checkbox ──────────────────────────────────────────────── */
    .stCheckbox label span {
        color: var(--text) !important;
    }

    /* ── Dividers ─────────────────────────────────────────────── */
    hr {
        border-color: var(--border) !important;
        opacity: 0.5;
    }

    /* ── Success / Error / Warning / Info alerts ──────────────── */
    .stSuccess { background-color: rgba(62,207,142,0.08) !important; border-left-color: var(--primary) !important; }
    .stError   { background-color: rgba(229,77,77,0.08) !important; }
    .stWarning { background-color: rgba(229,168,77,0.08) !important; }
    .stInfo    { background-color: rgba(91,141,239,0.08) !important; }

    /* ── Hide default Streamlit branding ──────────────────────── */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    header[data-testid="stHeader"] { background-color: var(--bg) !important; }

    /* ── Custom card class ────────────────────────────────────── */
    .card {
        background-color: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 1.25rem;
        margin-bottom: 1rem;
    }
    .card-title {
        font-size: 0.95rem;
        font-weight: 600;
        color: var(--text);
        margin-bottom: 0.25rem;
    }
    .card-desc {
        font-size: 0.8rem;
        color: var(--text-muted);
        margin-bottom: 1rem;
    }

    /* ── Page header ──────────────────────────────────────────── */
    .page-header {
        display: flex;
        align-items: center;
        gap: 1rem;
        margin-bottom: 1.5rem;
    }
    .page-icon {
        width: 48px;
        height: 48px;
        border-radius: 12px;
        background: var(--primary-dim);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 24px;
        flex-shrink: 0;
    }
    .page-title {
        font-size: 1.6rem;
        font-weight: 600;
        color: var(--text);
        margin: 0;
        line-height: 1.2;
    }
    .page-desc {
        font-size: 0.9rem;
        color: var(--text-muted);
        margin: 0;
    }

    /* ── Status badge ─────────────────────────────────────────── */
    .badge {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 500;
        border: 1px solid;
    }
    .badge-green {
        color: var(--primary);
        background: var(--primary-dim);
        border-color: rgba(62,207,142,0.25);
    }
    .badge-red {
        color: var(--destructive);
        background: rgba(229,77,77,0.1);
        border-color: rgba(229,77,77,0.25);
    }
    .badge-blue {
        color: var(--chart-blue);
        background: rgba(91,141,239,0.1);
        border-color: rgba(91,141,239,0.25);
    }
    .badge-yellow {
        color: #e5a93d;
        background: rgba(229,169,61,0.1);
        border-color: rgba(229,169,61,0.25);
    }
    .badge-muted {
        color: var(--text-muted);
        background: rgba(255,255,255,0.04);
        border-color: var(--border);
    }

    /* ── Stat card (metric-like) ──────────────────────────────── */
    .stat-card {
        background-color: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 1rem;
    }
    .stat-value {
        font-size: 1.5rem;
        font-weight: 600;
        font-family: 'SF Mono', 'Fira Code', monospace;
        color: var(--primary);
    }
    .stat-label {
        font-size: 0.75rem;
        color: var(--text-muted);
    }

    /* ── Task checklist ───────────────────────────────────────── */
    .task-item {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        padding: 0.75rem;
        border-radius: 8px;
        border: 1px solid var(--border);
        margin-bottom: 0.5rem;
        font-size: 0.875rem;
    }
    .task-done    { background: rgba(62,207,142,0.04); border-color: rgba(62,207,142,0.15); }
    .task-running { background: rgba(229,168,77,0.04); border-color: rgba(229,168,77,0.15); }
    .task-pending { background: rgba(255,255,255,0.02); }
    .task-dot {
        width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0;
    }
    .dot-green  { background: var(--primary); }
    .dot-amber  { background: var(--chart-amber); animation: pulse 1.5s infinite; }
    .dot-grey   { background: var(--text-muted); opacity: 0.4; }

    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.4; }
    }

    /* ── Sidebar progress bar ─────────────────────────────────── */
    .sidebar-progress-track {
        height: 6px;
        background: rgba(255,255,255,0.08);
        border-radius: 3px;
        overflow: hidden;
        margin-top: 0.5rem;
    }
    .sidebar-progress-fill {
        height: 100%;
        background: var(--primary);
        border-radius: 3px;
        transition: width 0.3s ease;
    }

    /* ── Image previews ───────────────────────────────────────── */
    [data-testid="stImage"] {
        border-radius: 8px;
        overflow: hidden;
        border: 1px solid var(--border);
    }

    /* ── Tabs ─────────────────────────────────────────────────── */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0;
        background: transparent;
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent !important;
        color: var(--text-muted) !important;
        border-bottom: 2px solid transparent;
        padding: 0.5rem 1rem;
    }
    .stTabs [aria-selected="true"] {
        color: var(--primary) !important;
        border-bottom-color: var(--primary) !important;
    }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════════════

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = Path(__file__).resolve().parent / ".dashboard_state.json"

# Lucide SVG paths — extracted from lucide-static v1.14.0 (ISC license)
# Matches the exact icons from the Next.js pipeline-sidebar.tsx
_ICON_PATHS = {
    "wrench":         '<path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.106-3.105c.32-.322.863-.22.983.218a6 6 0 0 1-8.259 7.057l-7.91 7.91a1 1 0 0 1-2.999-3l7.91-7.91a6 6 0 0 1 7.057-8.259c.438.12.54.662.219.984z"/>',
    "folder-open":    '<path d="m6 14 1.5-2.9A2 2 0 0 1 9.24 10H20a2 2 0 0 1 1.94 2.5l-1.54 6a2 2 0 0 1-1.95 1.5H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h3.9a2 2 0 0 1 1.69.9l.81 1.2a2 2 0 0 0 1.67.9H18a2 2 0 0 1 2 2v2"/>',
    "upload":         '<path d="M12 3v12"/><path d="m17 8-5-5-5 5"/><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>',
    "server":         '<rect width="20" height="8" x="2" y="2" rx="2"/><rect width="20" height="8" x="2" y="14" rx="2"/><line x1="6" x2="6.01" y1="6" y2="6"/><line x1="6" x2="6.01" y1="18" y2="18"/>',
    "map":            '<path d="M14.106 5.553a2 2 0 0 0 1.788 0l3.659-1.83A1 1 0 0 1 21 4.619v12.764a1 1 0 0 1-.553.894l-4.553 2.277a2 2 0 0 1-1.788 0l-4.212-2.106a2 2 0 0 0-1.788 0l-3.659 1.83A1 1 0 0 1 3 19.381V6.618a1 1 0 0 1 .553-.894l4.553-2.277a2 2 0 0 1 1.788 0z"/><path d="M15 5.764v15"/><path d="M9 3.236v15"/>',
    "aperture":       '<circle cx="12" cy="12" r="10"/><path d="m14.31 8 5.74 9.94"/><path d="M9.69 8h11.48"/><path d="m7.38 12 5.74-9.94"/><path d="M9.69 16 3.95 6.06"/><path d="M14.31 16H2.83"/><path d="m16.62 12-5.74 9.94"/>',
    "sparkles":       '<path d="M11.017 2.814a1 1 0 0 1 1.966 0l1.051 5.558a2 2 0 0 0 1.594 1.594l5.558 1.051a1 1 0 0 1 0 1.966l-5.558 1.051a2 2 0 0 0-1.594 1.594l-1.051 5.558a1 1 0 0 1-1.966 0l-1.051-5.558a2 2 0 0 0-1.594-1.594l-5.558-1.051a1 1 0 0 1 0-1.966l5.558-1.051a2 2 0 0 0 1.594-1.594z"/><path d="M20 2v4"/><path d="M22 4h-4"/><circle cx="4" cy="20" r="2"/>',
    "tag":            '<path d="M12.586 2.586A2 2 0 0 0 11.172 2H4a2 2 0 0 0-2 2v7.172a2 2 0 0 0 .586 1.414l8.704 8.704a2.426 2.426 0 0 0 3.42 0l6.58-6.58a2.426 2.426 0 0 0 0-3.42z"/><circle cx="7.5" cy="7.5" r=".5" fill="currentColor"/>',
    "eye":            '<path d="M2.062 12.348a1 1 0 0 1 0-.696 10.75 10.75 0 0 1 19.876 0 1 1 0 0 1 0 .696 10.75 10.75 0 0 1-19.876 0"/><circle cx="12" cy="12" r="3"/>',
    "tree-pine":      '<path d="m17 14 3 3.3a1 1 0 0 1-.7 1.7H4.7a1 1 0 0 1-.7-1.7L7 14h-.3a1 1 0 0 1-.7-1.7L9 9h-.2A1 1 0 0 1 8 7.3L12 3l4 4.3a1 1 0 0 1-.8 1.7H15l3 3.3a1 1 0 0 1-.7 1.7H17Z"/><path d="M12 22v-3"/>',
    "zap":            '<path d="M4 14a1 1 0 0 1-.78-1.63l9.9-10.2a.5.5 0 0 1 .86.46l-1.92 6.02A1 1 0 0 0 13 10h7a1 1 0 0 1 .78 1.63l-9.9 10.2a.5.5 0 0 1-.86-.46l1.92-6.02A1 1 0 0 0 11 14z"/>',
    "activity":       '<path d="M22 12h-2.48a2 2 0 0 0-1.93 1.46l-2.35 8.36a.25.25 0 0 1-.48 0L9.24 2.18a.25.25 0 0 0-.48 0l-2.35 8.36A2 2 0 0 1 4.49 12H2"/>',
    "check-circle-2": '<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/>',
    "circle":         '<circle cx="12" cy="12" r="10"/>',
    "clock":          '<circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/>',
    "x-circle":       '<circle cx="12" cy="12" r="10"/><path d="m15 9-6 6"/><path d="m9 9 6 6"/>',
    "play":           '<path d="M5 5a2 2 0 0 1 3.008-1.728l11.997 6.998a2 2 0 0 1 .003 3.458l-12 7A2 2 0 0 1 5 19z"/>',
    "square":         '<rect width="18" height="18" x="3" y="3" rx="2"/>',
    "rotate-ccw":     '<path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/>',
    "download":       '<path d="M12 15V3"/><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m7 10 5 5 5-5"/>',
    "share-2":        '<circle cx="18" cy="5" r="3"/><circle cx="6" cy="12" r="3"/><circle cx="18" cy="19" r="3"/><line x1="8.59" x2="15.42" y1="13.51" y2="17.49"/><line x1="15.41" x2="8.59" y1="6.51" y2="10.49"/>',
}

STEPS = [
    ("pod_config",    "Pod Config",    "wrench"),
    ("data_prep",     "Data Prep",     "folder-open"),
    ("upload",        "Upload",        "upload"),
    ("pod_setup",     "Pod Setup",     "server"),
    ("colmap",        "COLMAP",        "map"),
    ("undistort",     "Undistort",     "aperture"),
    ("train",         "Train 3DGS",    "sparkles"),
    ("filter",        "Filter",        "zap"),
    ("label_lift",    "Label Lifting", "tag"),
    ("viewer",        "Viewer",        "eye"),
]

STEP_DEPS = {
    "pod_config":    [],
    "data_prep":     [],
    "upload":        ["pod_config", "data_prep"],
    "pod_setup":     ["pod_config"],
    "colmap":        ["upload", "pod_setup"],
    "undistort":     ["colmap"],
    "train":         ["undistort"],
    "filter":        ["train"],
    "label_lift":    ["filter"],
    "viewer":        ["train"],
}


# ═══════════════════════════════════════════════════════════════════════════════
# Session state
# ═══════════════════════════════════════════════════════════════════════════════

def init_state():
    if "initialised" in st.session_state:
        return
    st.session_state["initialised"] = True
    st.session_state["active_step"] = "pod_config"
    st.session_state["config"] = {
        "ssh_alias":        "runpod",
        "local_data_dir":   "",
        "dataset_name":     "eucalyptus_01",
        "remote_workspace": "/workspace",
        "training_iters":   30000,
        # S3 transfer (much faster than SSH rsync; sidesteps RunPod proxy throttling)
        "s3_endpoint":      "https://s3api-eur-no-1.runpod.io",
        "s3_region":        "eur-no-1",
        "s3_bucket":        "",
        "s3_profile":       "runpod",
        "s3_creds_set":     False,
        # On RunPod, the S3 bucket is the pod's /workspace volume. When True,
        # Stage 1 already populates the pod (Stage 2 is a no-op) and Stage 4
        # cleanup must NOT run (it would delete the actual pod data).
        "s3_is_pod_volume": True,
        # GitHub PAT for cloning private repos to the pod (optional, kept locally only)
        "github_pat":       "",
        "repo_url":         "https://github.com/ananthakrishnanp/forest3dgs.git",
    }
    st.session_state["steps"] = {}
    for key, _, _ in STEPS:
        st.session_state["steps"][key] = {
            "status": "not_started", "log": "", "result": {},
        }
    st.session_state["train_metrics"] = []
    _load_state()


def _save_state():
    data = {
        "config": st.session_state["config"],
        "steps": {
            k: {"status": v["status"], "result": v.get("result", {})}
            for k, v in st.session_state["steps"].items()
        },
    }
    CONFIG_PATH.write_text(json.dumps(data, indent=2))


def _load_state():
    if not CONFIG_PATH.exists():
        return
    try:
        saved = json.loads(CONFIG_PATH.read_text())
        st.session_state["config"].update(saved.get("config", {}))
        for k, v in saved.get("steps", {}).items():
            if k in st.session_state["steps"]:
                st.session_state["steps"][k]["status"] = v.get("status", "not_started")
                st.session_state["steps"][k]["result"] = v.get("result", {})
    except Exception:
        pass


# ═══════════════════════════════════════════════════════════════════════════════
# S3 helpers — faster than SSH rsync via RunPod's S3-compatible storage
# ═══════════════════════════════════════════════════════════════════════════════

def _find_aws() -> str:
    """Locate the aws CLI even when streamlit was launched with a stripped PATH
    (common when started from Launchpad/Finder rather than a shell)."""
    import shutil
    found = shutil.which("aws")
    if found:
        return found
    for cand in ("/opt/homebrew/bin/aws", "/usr/local/bin/aws", "/opt/homebrew/sbin/aws"):
        if Path(cand).exists():
            return cand
    return "aws"  # fall back; will surface as FileNotFoundError on call


def _enriched_env() -> dict:
    """Return os.environ with /opt/homebrew/bin and /usr/local/bin prepended to PATH,
    so subprocess.run can find aws/scp/ssh installed via Homebrew."""
    env = os.environ.copy()
    extra = ["/opt/homebrew/bin", "/usr/local/bin", "/opt/homebrew/sbin"]
    cur = env.get("PATH", "")
    parts = cur.split(":") if cur else []
    for p in reversed(extra):
        if p not in parts:
            parts.insert(0, p)
    env["PATH"] = ":".join(parts)
    return env


def aws_run(args: list, timeout: int = 60) -> tuple:
    """Run aws CLI locally with the configured profile + endpoint."""
    cfg = st.session_state["config"]
    profile = cfg.get("s3_profile", "runpod")
    endpoint = cfg.get("s3_endpoint", "")
    cmd = [_find_aws(), "--profile", profile]
    if endpoint:
        cmd += ["--endpoint-url", endpoint]
    cmd += args
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout, env=_enriched_env())
        return proc.returncode, proc.stdout, proc.stderr
    except FileNotFoundError:
        return -1, "", "aws CLI not found in PATH (try: brew install awscli)"
    except subprocess.TimeoutExpired:
        return -1, "", "aws command timed out"
    except Exception as e:
        return -1, "", str(e)


def save_s3_creds_to_aws(profile: str, access_key: str, secret_key: str, region: str):
    """Write or replace S3 credentials in ~/.aws/{credentials,config} for the
    given profile. Avoids putting secrets in dashboard state.json."""
    aws_dir = Path.home() / ".aws"
    aws_dir.mkdir(parents=True, exist_ok=True)

    creds_path = aws_dir / "credentials"
    config_path = aws_dir / "config"

    # ── credentials file ──
    creds_text = creds_path.read_text() if creds_path.exists() else ""
    creds_block = (
        f"[{profile}]\n"
        f"aws_access_key_id = {access_key}\n"
        f"aws_secret_access_key = {secret_key}\n"
    )
    pattern = rf'(?ms)^\[{re.escape(profile)}\][^\[]*'
    new_creds, n = re.subn(pattern, creds_block + "\n", creds_text)
    if n == 0:
        sep = "" if creds_text.endswith("\n\n") or not creds_text else \
              ("\n" if creds_text.endswith("\n") else "\n\n")
        new_creds = creds_text + sep + creds_block
    creds_path.write_text(new_creds)
    creds_path.chmod(0o600)

    # ── config file (region + output) ──
    config_text = config_path.read_text() if config_path.exists() else ""
    config_block = (
        f"[profile {profile}]\n"
        f"region = {region}\n"
        f"output = json\n"
    )
    pattern2 = rf'(?ms)^\[profile {re.escape(profile)}\][^\[]*'
    new_config, n2 = re.subn(pattern2, config_block + "\n", config_text)
    if n2 == 0:
        sep = "" if config_text.endswith("\n\n") or not config_text else \
              ("\n" if config_text.endswith("\n") else "\n\n")
        new_config = config_text + sep + config_block
    config_path.write_text(new_config)


def s3_test_access() -> tuple:
    """Verify S3 credentials work by listing the bucket root.
    Returns (ok: bool, message: str)."""
    cfg = st.session_state["config"]
    bucket = cfg.get("s3_bucket", "").strip()
    if not bucket:
        return False, "S3 bucket not set"
    rc, out, err = aws_run(["s3", "ls", f"s3://{bucket}/", "--page-size", "100"], timeout=30)
    if rc == 0:
        n_lines = len([l for l in out.splitlines() if l.strip()])
        return True, f"✓ Bucket reachable ({n_lines} top-level entries)"
    return False, (err or out).strip()[:200]


# ═══════════════════════════════════════════════════════════════════════════════
# SSH helpers
# ═══════════════════════════════════════════════════════════════════════════════

def ssh_run(cmd: str, alias: str = None, timeout: int = 30) -> tuple:
    alias = alias or st.session_state["config"]["ssh_alias"]
    try:
        proc = subprocess.run(
            ["ssh", alias, cmd],
            capture_output=True, text=True, timeout=timeout,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        return -1, "", "SSH command timed out"
    except Exception as e:
        return -1, "", str(e)


def start_ssh_stream(cmd: str, step_key: str):
    alias = st.session_state["config"]["ssh_alias"]
    log_buffer = deque(maxlen=5000)
    step_dict = st.session_state["steps"][step_key]
    session = st.session_state
    session[f"{step_key}_log_buffer"] = log_buffer
    session[f"{step_key}_running"] = True
    step_dict["status"] = "running"
    step_dict["log"] = ""
    _save_state()

    def _run():
        try:
            proc = subprocess.Popen(
                ["ssh", "-tt", alias, cmd],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1,
            )
            for line in proc.stdout:
                clean = line.rstrip("\n\r")
                log_buffer.append(clean)
                if step_key == "train":
                    _parse_training_line(clean)
            proc.wait()
            step_dict["status"] = "done" if proc.returncode == 0 else "error"
        except Exception as e:
            log_buffer.append(f"ERROR: {e}")
            step_dict["status"] = "error"
        finally:
            step_dict["log"] = "\n".join(log_buffer)
            session[f"{step_key}_running"] = False
            _save_state()

    threading.Thread(target=_run, daemon=True).start()


def start_local_stream(cmd: list, step_key: str):
    log_buffer = deque(maxlen=5000)
    step_dict = st.session_state["steps"][step_key]
    session = st.session_state
    session[f"{step_key}_log_buffer"] = log_buffer
    session[f"{step_key}_running"] = True
    step_dict["status"] = "running"
    step_dict["log"] = ""
    _save_state()

    # Capture an enriched PATH so the subprocess sees aws/scp/ssh from Homebrew
    # even when streamlit was launched without a full shell environment.
    enriched_env = _enriched_env()

    def _run():
        try:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1, env=enriched_env,
            )
            for line in proc.stdout:
                log_buffer.append(line.rstrip("\n\r"))
            proc.wait()
            step_dict["status"] = "done" if proc.returncode in (0, 23) else "error"
        except Exception as e:
            log_buffer.append(f"ERROR: {e}")
            step_dict["status"] = "error"
        finally:
            step_dict["log"] = "\n".join(log_buffer)
            session[f"{step_key}_running"] = False
            _save_state()

    threading.Thread(target=_run, daemon=True).start()


def _parse_training_line(line: str):
    m = re.search(r'\[ITER\s+(\d+)\].*?L1\s+([\d.]+)\s+PSNR\s+([\d.]+)', line)
    if m:
        st.session_state.setdefault("train_metrics", []).append({
            "iteration": int(m.group(1)),
            "L1": float(m.group(2)),
            "PSNR": float(m.group(3)),
        })


def is_step_running(key: str) -> bool:
    return st.session_state.get(f"{key}_running", False)

def get_live_log(key: str) -> str:
    return "\n".join(st.session_state.get(f"{key}_log_buffer", deque()))

def deps_met(key: str) -> bool:
    return all(
        st.session_state["steps"][d]["status"] == "done"
        for d in STEP_DEPS.get(key, [])
    )

def missing_deps(key: str) -> list:
    names = {k: n for k, n, _ in STEPS}
    return [names[d] for d in STEP_DEPS.get(key, [])
            if st.session_state["steps"][d]["status"] != "done"]

def reset_step(key: str):
    st.session_state["steps"][key] = {"status": "not_started", "log": "", "result": {}}
    if key == "train":
        st.session_state["train_metrics"] = []
    _save_state()


# ═══════════════════════════════════════════════════════════════════════════════
# Path helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _rpath(sub):
    return f"{st.session_state['config']['remote_workspace']}/{sub}"

def _data_dir():
    return _rpath(f"data/{st.session_state['config']['dataset_name']}")

def _output_dir():
    return _rpath(f"outputs/{st.session_state['config']['dataset_name']}")

def _model_dir():
    return f"{_output_dir()}/model"

def _ply_path():
    return f"{_model_dir()}/point_cloud/iteration_{st.session_state['config']['training_iters']}/point_cloud.ply"


# ═══════════════════════════════════════════════════════════════════════════════
# UI helpers
# ═══════════════════════════════════════════════════════════════════════════════

def lucide(name: str, size: int = 18, color: str = "currentColor") -> str:
    """Return an inline SVG for a Lucide icon."""
    paths = _ICON_PATHS.get(name, _ICON_PATHS.get("circle", ""))
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        f'stroke="{color}" stroke-width="2" stroke-linecap="round" '
        f'stroke-linejoin="round" style="display:inline-block;vertical-align:middle;">'
        f'{paths}</svg>'
    )


def page_header(icon_name: str, title: str, desc: str):
    icon_html = lucide(icon_name, size=24, color="var(--primary)")
    st.markdown(f"""
    <div class="page-header">
        <div class="page-icon">{icon_html}</div>
        <div>
            <p class="page-title">{title}</p>
            <p class="page-desc">{desc}</p>
        </div>
    </div>
    """, unsafe_allow_html=True)


def stat_card(value: str, label: str):
    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-value">{value}</div>
        <div class="stat-label">{label}</div>
    </div>
    """, unsafe_allow_html=True)


def badge(text: str, variant: str = "green"):
    st.markdown(
        f'<span class="badge badge-{variant}">{text}</span>',
        unsafe_allow_html=True,
    )


def task_list(tasks: list):
    """Render a task checklist. tasks = [(name, status), ...]
    Status is done/running/pending. Uses Lucide icons for indicators."""
    html = ""
    for name, status in tasks:
        cls = f"task-{status}"
        if status == "done":
            indicator = lucide("check-circle-2", size=16, color="var(--primary)")
            label = '<span class="badge badge-green" style="margin-left:auto">Done</span>'
        elif status == "running":
            indicator = f'<div class="task-dot dot-amber"></div>'
            label = '<span class="badge badge-blue" style="margin-left:auto">Running</span>'
        else:
            indicator = lucide("circle", size=16, color="var(--text-muted)")
            label = ""
        text_col = "var(--text-muted)" if status == "pending" else "var(--text)"
        html += f"""
        <div class="task-item {cls}">
            <span style="flex-shrink:0;display:flex;align-items:center;">{indicator}</span>
            <span style="flex:1; color:{text_col}">{name}</span>
            {label}
        </div>"""
    st.markdown(html, unsafe_allow_html=True)


def show_log(step_key: str):
    running = is_step_running(step_key)
    status = st.session_state["steps"][step_key]["status"]

    if running:
        log_text = get_live_log(step_key)
        if log_text:
            st.markdown("#### Live Output")
            lines = log_text.split("\n")
            st.code("\n".join(lines[-80:]), language="text")
            badge(f"Running... {len(lines)} lines captured", "blue")
        time.sleep(2)
        st.rerun()
    elif status in ("done", "error"):
        log_text = st.session_state["steps"][step_key].get("log", "")
        if log_text:
            with st.expander(
                f"Log Output ({len(log_text.splitlines())} lines)",
                expanded=(status == "error"),
            ):
                st.code(log_text[-15000:], language="text")
        if status == "error":
            st.error("Step failed. Check the log above for details.")


# ═══════════════════════════════════════════════════════════════════════════════
# Sidebar
# ═══════════════════════════════════════════════════════════════════════════════

def render_sidebar():
    with st.sidebar:
        # Logo / title — using Lucide tree-pine icon
        tree_icon = lucide("tree-pine", size=24, color="var(--primary)")
        st.markdown(f"""
        <div style="padding: 1.25rem 0.5rem 1rem; border-bottom: 1px solid var(--border); margin-bottom: 0.75rem;">
            <div style="display:flex; align-items:center; gap:0.75rem;">
                <div style="width:40px;height:40px;border-radius:10px;background:var(--primary-dim);
                            display:flex;align-items:center;justify-content:center;">{tree_icon}</div>
                <div>
                    <div style="font-weight:600;font-size:1.1rem;color:var(--text);">Forest 3DGS</div>
                    <div style="font-size:0.75rem;color:var(--text-muted);">Tree Reconstruction Pipeline</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Step nav — build as HTML buttons with Lucide icons + status dots
        for key, name, icon_name in STEPS:
            status = st.session_state["steps"][key]["status"]
            is_active = st.session_state["active_step"] == key
            is_past = status == "done"

            # Status dot colour
            dot_style = {
                "not_started": "background:var(--text-muted);opacity:0.3;",
                "running":     "background:var(--chart-amber);",
                "done":        "background:var(--primary);",
                "error":       "background:var(--destructive);",
            }[status]

            icon_col = "var(--primary)" if (is_active or is_past) else "var(--text-muted)"
            step_icon = lucide(icon_name, size=16, color=icon_col)

            # We use streamlit buttons but render a custom HTML label above
            # to get the icon + dot layout. The button text is plain.
            if st.button(f"  {name}", key=f"nav_{key}", use_container_width=True):
                st.session_state["active_step"] = key
                st.rerun()

        # Progress bar
        done_count = sum(1 for k, _, _ in STEPS if st.session_state["steps"][k]["status"] == "done")
        pct = int(100 * done_count / len(STEPS))
        st.markdown(f"""
        <div style="padding: 1rem 0.5rem; border-top: 1px solid var(--border); margin-top: 0.75rem;">
            <div style="display:flex; justify-content:space-between; font-size:0.75rem; color:var(--text-muted); margin-bottom:0.4rem;">
                <span>Pipeline Progress</span>
                <span style="color:var(--primary);">{done_count}/{len(STEPS)}</span>
            </div>
            <div class="sidebar-progress-track">
                <div class="sidebar-progress-fill" style="width:{pct}%"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.divider()

        if st.button("Run Full Pipeline", use_container_width=True, type="primary"):
            st.session_state["auto_run"] = True
            st.rerun()

        if st.button("Reset All Steps", use_container_width=True):
            for k, _, _ in STEPS:
                reset_step(k)
            st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# Panel renderers
# ═══════════════════════════════════════════════════════════════════════════════

def parse_ssh_command(cmd: str) -> dict | None:
    """Parse an SSH command string like
        'ssh root@203.0.113.10 -p 40187 -i ~/.ssh/id_ed25519'
    into its components. Returns None if no usable host found.

    Accepts arbitrary flag order. Pulls out:
      - user        (default 'root')
      - host        (IP or hostname)
      - port        (default 22)
      - identity    (default ~/.ssh/id_ed25519)
    Quietly ignores other ssh flags.
    """
    import shlex
    try:
        toks = shlex.split(cmd.strip())
    except Exception:
        return None
    if not toks:
        return None
    # Drop leading 'ssh'
    if toks[0] == "ssh":
        toks = toks[1:]

    user = "root"
    host = None
    port = "22"
    identity = "~/.ssh/id_ed25519"

    i = 0
    while i < len(toks):
        t = toks[i]
        if t == "-p" and i + 1 < len(toks):
            port = toks[i + 1]; i += 2; continue
        if t == "-i" and i + 1 < len(toks):
            identity = toks[i + 1]; i += 2; continue
        if t.startswith("-"):
            # Unknown flag; if it has a value, skip it too
            if i + 1 < len(toks) and not toks[i + 1].startswith("-"):
                i += 2
            else:
                i += 1
            continue
        # First non-flag is user@host or just host
        if "@" in t:
            user, host = t.split("@", 1)
        else:
            host = t
        i += 1

    if not host:
        return None
    return {"user": user, "host": host, "port": port, "identity": identity}


def update_ssh_config_alias(alias: str, parsed: dict) -> str:
    """Write or replace a Host block in ~/.ssh/config for `alias` using
    the parsed SSH command. Returns the rendered block.
    """
    config_path = Path.home() / ".ssh" / "config"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    if not config_path.exists():
        config_path.touch(mode=0o600)

    block = (
        f"Host {alias}\n"
        f"    HostName {parsed['host']}\n"
        f"    Port {parsed['port']}\n"
        f"    User {parsed['user']}\n"
        f"    IdentityFile {parsed['identity']}\n"
        f"    StrictHostKeyChecking accept-new\n"
        f"    ServerAliveInterval 30\n"
        f"    ServerAliveCountMax 4\n"
    )

    content = config_path.read_text() if config_path.exists() else ""
    # Replace any existing block for this alias (case-sensitive Host name)
    pattern = rf'(?m)^Host\s+{re.escape(alias)}\b.*?(?=^Host\s|\Z)'
    new_content, n_subs = re.subn(pattern, block + "\n", content, flags=re.DOTALL)
    if n_subs == 0:
        # Append a fresh block, separated by a blank line
        sep = "" if content.endswith("\n\n") or not content else ("\n" if content.endswith("\n") else "\n\n")
        new_content = content + sep + block
    config_path.write_text(new_content)
    config_path.chmod(0o600)
    return block


def render_pod_config():
    page_header("wrench", "Pod Configuration", "Configure SSH connection to your RunPod instance")

    cfg = st.session_state["config"]

    # ── Quick connect: paste SSH command ─────────────────────────
    with st.expander("⚡ Quick Connect — paste your RunPod SSH command", expanded=False):
        st.caption(
            "Paste the full SSH connection command from RunPod (e.g. "
            "`ssh root@203.0.113.10 -p 40187 -i ~/.ssh/id_ed25519`). "
            f"This will update `~/.ssh/config` for the **{cfg['ssh_alias']}** alias."
        )
        ssh_paste = st.text_input(
            "SSH command",
            placeholder="ssh root@<ip> -p <port> -i ~/.ssh/id_ed25519",
            key="ssh_paste_cmd",
            label_visibility="collapsed",
        )
        qcol1, qcol2 = st.columns([1, 3])
        with qcol1:
            apply = st.button("Apply", type="primary", key="ssh_paste_apply",
                              disabled=not ssh_paste.strip())
        if apply:
            parsed = parse_ssh_command(ssh_paste)
            if parsed is None:
                st.error("Couldn't parse — expected format `ssh user@host -p PORT -i KEY`.")
            else:
                block = update_ssh_config_alias(cfg["ssh_alias"], parsed)
                # Reset connection status so the user can retest
                reset_step("pod_config")
                st.success(
                    f"✓ Updated `~/.ssh/config` Host **{cfg['ssh_alias']}** → "
                    f"`{parsed['user']}@{parsed['host']}:{parsed['port']}`. "
                    "Click **Test Connection** below."
                )
                with qcol2:
                    st.code(block, language="text")
                _save_state()

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="card"><div class="card-title">Connection Settings</div><div class="card-desc">SSH and remote workspace configuration</div></div>', unsafe_allow_html=True)
        cfg["ssh_alias"] = st.text_input("SSH Host Alias", value=cfg["ssh_alias"],
                                         help="The alias defined in your ~/.ssh/config file")
        cfg["remote_workspace"] = st.text_input("Remote Workspace", value=cfg["remote_workspace"],
                                                 help="The base directory on the remote pod")

    with col2:
        st.markdown('<div class="card"><div class="card-title">Training Parameters</div><div class="card-desc">Dataset and training configuration</div></div>', unsafe_allow_html=True)
        cfg["dataset_name"] = st.text_input("Dataset Name", value=cfg["dataset_name"],
                                            help="Name of your dataset folder")
        cfg["training_iters"] = st.number_input("Training Iterations", value=cfg["training_iters"],
                                                 min_value=1000, max_value=100000, step=5000)

    st.divider()

    bcol1, bcol2, _ = st.columns([1, 1, 2])

    conn_status = st.session_state["steps"]["pod_config"]["status"]

    with bcol1:
        if st.button("⚡ Test Connection", type="primary"):
            with st.spinner("Connecting..."):
                rc, out, err = ssh_run(
                    "echo 'OK' && nvidia-smi --query-gpu=name,memory.total,memory.free "
                    "--format=csv,noheader,nounits",
                    timeout=15,
                )
            if rc == 0:
                st.session_state["steps"]["pod_config"]["status"] = "done"
                st.session_state["steps"]["pod_config"]["result"] = {"gpu_info": out.strip()}
                _save_state()
                st.rerun()
            else:
                st.session_state["steps"]["pod_config"]["status"] = "error"
                _save_state()
                st.error(f"Connection failed: {err}")

    with bcol2:
        if st.button("↻ Reset", key="reset_pod"):
            reset_step("pod_config")
            st.rerun()

    # Connection result
    if conn_status == "done":
        badge("✓ Connected", "green")
        gpu_info = st.session_state["steps"]["pod_config"]["result"].get("gpu_info", "")
        for line in gpu_info.split("\n"):
            line = line.strip()
            if line and line != "OK":
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 3:
                    cols = st.columns(3)
                    cols[0].metric("GPU", parts[0])
                    cols[1].metric("VRAM Total", f"{float(parts[1]):.0f} MB")
                    cols[2].metric("VRAM Free", f"{float(parts[2]):.0f} MB")
    elif conn_status == "error":
        badge("✗ Connection Failed", "red")

    # SSH config expander
    ssh_config = Path.home() / ".ssh" / "config"
    if ssh_config.exists():
        content = ssh_config.read_text()
        pattern = rf'Host\s+{re.escape(cfg["ssh_alias"])}\b.*?(?=\nHost\s|\Z)'
        match = re.search(pattern, content, re.DOTALL)
        if match:
            with st.expander("SSH Config Block"):
                st.code(match.group(0).strip(), language="text")

    # ── GitHub repo (private repo support) ─────────────────────
    st.divider()
    with st.expander("GitHub repo (for private repo cloning to the pod)", expanded=not cfg.get("github_pat")):
        gc1, gc2 = st.columns([3, 2])
        with gc1:
            cfg["repo_url"] = st.text_input(
                "Repo Clone URL",
                value=cfg.get("repo_url", "https://github.com/ananthakrishnanp/forest3dgs.git"),
            )
        with gc2:
            new_pat = st.text_input(
                "GitHub PAT (optional)",
                type="password",
                placeholder="ghp_xxxx" if not cfg.get("github_pat") else "•••••••• (saved)",
                help="Personal Access Token with `repo` scope. Stored locally in "
                     "dashboard state.json — never sent to the pod (only used to "
                     "build the clone URL on the fly).",
                key="github_pat_input",
            )
        if st.button("💾 Save PAT", disabled=not new_pat.strip(), key="save_pat"):
            cfg["github_pat"] = new_pat.strip()
            _save_state()
            st.success("✓ PAT saved. Now click **📥 Git Pull / Clone** on Pod Setup.")
            st.rerun()
        if cfg.get("github_pat"):
            badge(f"PAT saved (last 4: …{cfg['github_pat'][-4:]})", "green")
        else:
            badge("No PAT — public repos only", "yellow")

    # ── S3 Storage card ─────────────────────────────────────────
    st.divider()
    st.markdown(
        '<div class="card"><div class="card-title">S3 Storage (RunPod S3 API)</div>'
        '<div class="card-desc">Used for fast Local→Pod transfers. SSH rsync is slow '
        'through RunPod\'s proxy — S3 multipart upload is 10-30× faster.</div></div>',
        unsafe_allow_html=True,
    )

    s3c1, s3c2 = st.columns(2)
    with s3c1:
        cfg["s3_endpoint"] = st.text_input(
            "S3 Endpoint URL",
            value=cfg.get("s3_endpoint", "https://s3api-eur-no-1.runpod.io"),
            help="From RunPod → Storage → S3 API",
        )
        cfg["s3_region"] = st.text_input(
            "S3 Region", value=cfg.get("s3_region", "eur-no-1"),
        )
    with s3c2:
        cfg["s3_bucket"] = st.text_input(
            "S3 Bucket Name",
            value=cfg.get("s3_bucket", ""),
            placeholder="9nwcc8b123",
            help="Bucket ID from RunPod",
        )
        cfg["s3_profile"] = st.text_input(
            "Local AWS Profile",
            value=cfg.get("s3_profile", "runpod"),
            help="Profile name in ~/.aws/credentials (will be created/updated)",
        )

    s3_access = st.text_input(
        "Access Key ID",
        type="password" if cfg.get("s3_creds_set") else "default",
        placeholder="user_xxxxxxxxxxxxxxxxxxxxxxxxxx" if not cfg.get("s3_creds_set") else "•••••••• (already saved — paste here only to overwrite)",
        key="s3_access_input",
    )
    s3_secret = st.text_input(
        "Secret Access Key",
        type="password",
        placeholder="rps_xxxxxxxxxxxxxxxxxxxxxxxx" if not cfg.get("s3_creds_set") else "•••••••• (already saved — paste here only to overwrite)",
        key="s3_secret_input",
    )

    sb1, sb2, _ = st.columns([1, 1, 2])
    with sb1:
        save_disabled = not (s3_access.strip() and s3_secret.strip() and cfg.get("s3_bucket", "").strip())
        if st.button("💾 Save S3 Creds", type="primary", disabled=save_disabled, key="save_s3_creds"):
            try:
                save_s3_creds_to_aws(cfg["s3_profile"], s3_access.strip(),
                                     s3_secret.strip(), cfg["s3_region"])
                cfg["s3_creds_set"] = True
                _save_state()
                st.success(f"✓ Saved to ~/.aws/credentials [{cfg['s3_profile']}]")
                st.rerun()
            except Exception as e:
                st.error(f"Failed to write creds: {e}")
    with sb2:
        if st.button("🧪 Test S3 Access", disabled=not cfg.get("s3_creds_set"), key="test_s3"):
            with st.spinner("Listing bucket..."):
                ok, msg = s3_test_access()
            (st.success if ok else st.error)(msg)

    if cfg.get("s3_creds_set"):
        badge(f"S3 profile saved: {cfg['s3_profile']} → s3://{cfg.get('s3_bucket','?')}/", "green")
    else:
        badge("S3 not configured — fill in keys + bucket above", "yellow")

    cfg["s3_is_pod_volume"] = st.checkbox(
        "S3 bucket IS the pod's /workspace volume (RunPod default)",
        value=cfg.get("s3_is_pod_volume", True),
        help="When ON: uploading to s3://bucket/data/foo/ also writes to "
             "/workspace/data/foo/ on the pod. Stage 2 (pull) is then a no-op "
             "and Stage 4 (cleanup) is SKIPPED to prevent deleting your pod data.",
    )
    _save_state()


def render_data_prep():
    page_header("folder-open", "Data Preparation", "Prepare and validate image + mask data for reconstruction")

    cfg = st.session_state["config"]

    _DEFAULT_SRC = "./data/synthetic/eucalyptus_01"

    # ── Source folder input ──────────────────────────────────────
    src_dir = st.text_input(
        "Source Directory",
        value=cfg.get("raw_source_dir", _DEFAULT_SRC),
        placeholder=_DEFAULT_SRC,
        help="Parent folder containing images/ and masks/ from render_scene.py",
        key="raw_source_input",
    )
    cfg["raw_source_dir"] = src_dir

    # Derived paths
    img_dir_path = Path(src_dir) / "images" if src_dir else None
    msk_dir_path = Path(src_dir) / "masks" if src_dir else None
    out_dir = str(Path(src_dir).parent / (Path(src_dir).name + "_prepared")) if src_dir else ""
    cfg["local_data_dir"] = out_dir

    # Defaults for resize/subsample (stored in config so Advanced can override)
    resize_w = cfg.get("prep_resize_w", 1920)
    resize_h = cfg.get("prep_resize_h", 1080)
    subsample = cfg.get("prep_subsample", 1)

    # ── Advanced options (collapsed) ─────────────────────────────
    with st.expander("Advanced Options"):
        oc1, oc2, oc3 = st.columns(3)
        with oc1:
            resize_w = st.number_input("Resize Width", value=resize_w, min_value=0, step=256,
                                        help="0 = keep original. Default 1920")
            cfg["prep_resize_w"] = resize_w
        with oc2:
            resize_h = st.number_input("Resize Height", value=resize_h, min_value=0, step=256,
                                        help="0 = keep original. Default 1080")
            cfg["prep_resize_h"] = resize_h
        with oc3:
            subsample = st.number_input("Subsample", value=subsample, min_value=1, max_value=10,
                                         help="Keep every Nth image (1 = all)")
            cfg["prep_subsample"] = subsample
        st.caption(f"Output → `{out_dir}`")

    _save_state()

    # ── Live scan ────────────────────────────────────────────────
    n_img = 0
    n_msk = 0
    n_matched = 0
    n_img_only = 0
    n_msk_only = 0
    img_stems: set = set()
    msk_stems: set = set()

    if img_dir_path and img_dir_path.exists():
        img_stems = {p.stem for p in img_dir_path.glob("*.png")}
        n_img = len(img_stems)
    if msk_dir_path and msk_dir_path.exists():
        msk_stems = {p.stem for p in msk_dir_path.glob("*.png")}
        n_msk = len(msk_stems)

    if img_stems and msk_stems:
        n_matched = len(img_stems & msk_stems)
        n_img_only = len(img_stems - msk_stems)
        n_msk_only = len(msk_stems - img_stems)
    elif img_stems:
        n_matched = n_img

    after_sub = max(1, n_matched // subsample) if n_matched else 0

    sc1, sc2, sc3, sc4 = st.columns(4)
    with sc1:
        st.metric("Images", n_img)
    with sc2:
        st.metric("Masks", n_msk)
    with sc3:
        st.metric("Matched", n_matched)
    with sc4:
        st.metric("Output", f"{after_sub} @ {resize_w}×{resize_h}" if resize_w > 0 else str(after_sub))

    if n_img_only:
        st.warning(f"{n_img_only} images without masks — will be skipped")
    if n_msk_only:
        st.warning(f"{n_msk_only} masks without images — will be skipped")
    if not img_dir_path or not img_dir_path.exists():
        st.error(f"images/ not found in `{src_dir}`")
    if n_img and not n_msk:
        st.warning("No masks/ folder found — images only")

    st.divider()

    # ── Action buttons ───────────────────────────────────────────
    bc1, bc2, _ = st.columns([1, 1, 2])
    with bc1:
        if st.button("▶ Prepare Data", type="primary", disabled=is_step_running("data_prep") or n_matched == 0):
            _run_prepare_inline(
                raw_images_dir=str(img_dir_path),
                raw_masks_dir=str(msk_dir_path) if msk_dir_path and msk_dir_path.exists() else "",
                output_dir=out_dir,
                resize_w=resize_w,
                resize_h=resize_h,
                subsample=subsample,
            )
            st.rerun()

    with bc2:
        if st.button("↻ Reset", key="reset_data"):
            reset_step("data_prep")
            st.rerun()

    show_log("data_prep")

    # Show validation if done
    status = st.session_state["steps"]["data_prep"]["status"]
    if status == "done" and out_dir and Path(out_dir).exists():
        _show_data_validation(Path(out_dir))


# ─── Inline preparation (no subprocess) ─────────────────────────────────────

def _is_corrupt_grayscale(rgb_path: Path, threshold: float = 2.0) -> bool:
    """Detect UE5 color-pass fallback (rendered as grayscale/depth instead of RGB).

    The threading bug we hit in eucalyptus_01 produced frames where the color
    pass silently fell back to a single-channel render — file size ~2 MB
    instead of ~15 MB, R=G=B everywhere. Filename and dimensions looked fine.

    We score chromaticity as mean(|R-G| + |G-B|). Normal path-traced frames
    score ~45+ in 8-bit space; corrupt grayscale frames score ~0.
    """
    try:
        from PIL import Image as PILImage
        import numpy as _np
        # Subsample for speed — full image not needed
        arr = _np.array(PILImage.open(rgb_path).convert("RGB").resize((256, 256)),
                        dtype=_np.int16)
        chroma = _np.abs(arr[..., 0] - arr[..., 1]) + _np.abs(arr[..., 1] - arr[..., 2])
        return float(chroma.mean()) < threshold
    except Exception:
        return False


def _smart_pair_with_shift(rgb_stems, msk_stems, log_fn):
    """Pair RGB ↔ mask by filename, with shift-detection for UE5 mask-pass dropouts.

    Background: when the UE5 mask-render pass drops frames mid-sequence (e.g.
    threading glitch lost mask 0113 and 0114), the mask filename counter does
    NOT compensate — subsequent masks resume with offset filenames. So
    mask 0115 actually corresponds to the camera position of RGB 0113, mask
    0116 → RGB 0114, etc. Naive stem-matching silently pairs visually
    misaligned RGB/mask combos for ~half the dataset.

    This function:
      1. Detects a single contiguous gap in mask filenames
      2. Computes the shift = gap size
      3. Pairs mask N ↔ RGB N for N below the gap, mask N ↔ RGB (N - shift) above it

    Returns list of (rgb_stem, mask_stem) tuples. If filenames aren't
    numeric or no clean single gap is found, falls back to plain stem match.
    """
    rgb_set = set(rgb_stems)
    msk_set = set(msk_stems)

    # Plain-stem fallback for non-numeric or trivially-matching cases
    def _plain():
        return [(s, s) for s in sorted(rgb_set & msk_set)]

    # Need numeric filenames to detect a gap
    if not all(s.isdigit() for s in msk_stems) or not msk_stems:
        return _plain()

    msk_ids = sorted(int(s) for s in msk_stems)
    rgb_ids_set = {int(s) for s in rgb_stems if s.isdigit()}
    if not rgb_ids_set:
        return _plain()

    # Find gaps in mask IDs (a "gap" = consecutive IDs missing in mask range)
    gaps = []
    for i in range(1, len(msk_ids)):
        delta = msk_ids[i] - msk_ids[i - 1]
        if delta > 1:
            gaps.append((msk_ids[i - 1] + 1, delta - 1))  # (first_missing, count)

    if not gaps:
        # No mask-side gaps → plain match (every mask has a counterpart in stem space)
        return _plain()

    if len(gaps) > 1:
        log_fn(f"  ⚠ multiple mask gaps detected ({len(gaps)}); skipping shift-pairing")
        return _plain()

    gap_start, gap_size = gaps[0]
    log_fn(f"  Detected mask-pass dropout: {gap_size} mask(s) missing starting at id "
           f"{gap_start:04d}. Applying shift={gap_size} to masks >= {gap_start + gap_size}.")

    # Stem width (for zero-padding output filenames)
    width = max((len(s) for s in msk_stems if s.isdigit()), default=4)

    pairs = []
    for m_id in msk_ids:
        if m_id < gap_start:
            rgb_id = m_id
        else:
            rgb_id = m_id - gap_size
        if rgb_id in rgb_ids_set:
            pairs.append((f"{rgb_id:0{width}d}", f"{m_id:0{width}d}"))
    log_fn(f"  Shifted-pairing produced {len(pairs)} aligned RGB/mask pairs")
    return pairs


def _run_prepare_inline(
    raw_images_dir: str,
    raw_masks_dir: str,
    output_dir: str,
    resize_w: int,
    resize_h: int,
    subsample: int,
    step_key: str = "data_prep",
):
    """Match images↔masks by filename, drop orphans, composite RGBA→RGB,
    resize, re-index sequentially.  Runs in a background thread."""
    from PIL import Image as PILImage

    log_buffer = deque(maxlen=5000)
    # Capture mutable refs BEFORE spawning thread — st.session_state may
    # become inaccessible from a background thread after Streamlit reruns.
    step_dict = st.session_state["steps"][step_key]
    session = st.session_state

    session[f"{step_key}_log_buffer"] = log_buffer
    session[f"{step_key}_running"] = True
    step_dict["status"] = "running"
    step_dict["log"] = ""
    _save_state()

    def _log(msg: str):
        log_buffer.append(msg)

    def _run():
        try:
            img_dir = Path(raw_images_dir)
            msk_dir = Path(raw_masks_dir) if raw_masks_dir else None
            out = Path(output_dir)
            out_imgs = out / "images"
            out_msks = out / "masks"
            out_imgs.mkdir(parents=True, exist_ok=True)
            if msk_dir and msk_dir.exists():
                out_msks.mkdir(parents=True, exist_ok=True)

            # Discover raw files
            img_files = {p.stem: p for p in sorted(img_dir.glob("*.png"))}
            msk_files = {}
            if msk_dir and msk_dir.exists():
                msk_files = {p.stem: p for p in sorted(msk_dir.glob("*.png"))}

            # ── Detect corrupt grayscale RGBs (UE5 color-pass fallback bug) ──
            corrupt_rgbs = set()
            if img_files:
                _log("Scanning RGBs for grayscale corruption (chromaticity check) ...")
                for stem, p in img_files.items():
                    if _is_corrupt_grayscale(p):
                        corrupt_rgbs.add(stem)
                if corrupt_rgbs:
                    _log(f"  ⚠ {len(corrupt_rgbs)} corrupt grayscale RGB(s) detected — "
                         f"excluding: {sorted(corrupt_rgbs)[:5]}"
                         f"{'...' if len(corrupt_rgbs) > 5 else ''}")
                else:
                    _log("  ✓ all RGBs have normal chromaticity")
            valid_rgb_stems = set(img_files.keys()) - corrupt_rgbs

            # ── Pair RGB ↔ mask, with shift-detection for mask-pass dropouts ──
            if msk_files:
                pairs = _smart_pair_with_shift(valid_rgb_stems, set(msk_files.keys()), _log)
                # Report orphans
                used_rgb = {r for r, _ in pairs}
                used_msk = {m for _, m in pairs}
                img_only = valid_rgb_stems - used_rgb
                msk_only = set(msk_files.keys()) - used_msk
                if img_only:
                    _log(f"  {len(img_only)} RGB(s) unpaired: "
                         f"{sorted(img_only)[:5]}{'...' if len(img_only) > 5 else ''}")
                if msk_only:
                    _log(f"  {len(msk_only)} mask(s) unpaired: "
                         f"{sorted(msk_only)[:5]}{'...' if len(msk_only) > 5 else ''}")
            else:
                pairs = [(s, None) for s in sorted(valid_rgb_stems)]
                _log("No masks — processing images only")

            _log(f"Matched {len(pairs)} pairs")

            if subsample > 1:
                pairs = pairs[::subsample]
                _log(f"Subsampled → {len(pairs)}")

            if not pairs:
                _log("ERROR: nothing to process")
                step_dict["status"] = "error"
                return

            target = (resize_w, resize_h) if resize_w > 0 and resize_h > 0 else None
            _log(f"Resize: {resize_w}×{resize_h}" if target else "Resize: original")
            _log(f"Output: {out}")
            _log("─" * 50)

            for idx, (rgb_stem, msk_stem) in enumerate(pairs):
                dst_name = f"{idx:04d}.png"

                # Image: composite RGBA → RGB
                img = PILImage.open(img_files[rgb_stem])
                if img.mode == "RGBA":
                    bg = PILImage.new("RGB", img.size, (255, 255, 255))
                    bg.paste(img, mask=img.split()[3])
                    img = bg
                else:
                    img = img.convert("RGB")
                if target and img.size != target:
                    img = img.resize(target, PILImage.LANCZOS)
                img.save(out_imgs / dst_name, optimize=False)

                # Mask: flatten to grayscale, resize. NOTE: the source mask
                # filename may be different from the RGB filename (after
                # shift-pairing), but we save the mask under the SAME index
                # as its paired RGB so downstream stem-matching works.
                if msk_stem is not None and msk_stem in msk_files:
                    msk = PILImage.open(msk_files[msk_stem])
                    if msk.mode != "L":
                        msk = msk.convert("L")
                    if target and msk.size != target:
                        msk = msk.resize(target, PILImage.NEAREST)
                    msk.save(out_msks / dst_name, optimize=False)

                if idx % 50 == 0 or idx == len(pairs) - 1:
                    sfx = f" (mask: {msk_stem}.png)" if (msk_stem and msk_stem != rgb_stem) else ""
                    _log(f"  [{idx+1:3d}/{len(pairs)}]  {rgb_stem}.png → {dst_name}{sfx}")

            # Manifest with alignment-correction details
            import json as _json
            shifted_pairs = [(r, m) for r, m in pairs if m is not None and m != r]
            with open(out / "manifest.json", "w") as f:
                _json.dump({
                    "source_images": raw_images_dir,
                    "source_masks":  raw_masks_dir or "",
                    "count":         len(pairs),
                    "resize":        list(target) if target else "original",
                    "subsample":     subsample,
                    "corrupt_rgbs_excluded": sorted(corrupt_rgbs),
                    "shift_paired":  [{"rgb": r, "mask": m} for r, m in shifted_pairs[:50]],
                    "n_shift_paired": len(shifted_pairs),
                }, f, indent=2)

            _log("─" * 50)
            _log(f"✓ {len(pairs)} images → {out_imgs}")
            if msk_files:
                _log(f"✓ {len(pairs)} masks  → {out_msks}")
            if corrupt_rgbs:
                _log(f"  excluded {len(corrupt_rgbs)} corrupt RGBs")
            if shifted_pairs:
                _log(f"  re-paired {len(shifted_pairs)} masks under shifted-pairing scheme")

            step_dict["status"] = "done"
            step_dict["result"] = {
                "n_images": len(pairs),
                "n_masks": len(pairs) if msk_files else 0,
                "data_dir": str(out),
                "corrupt_rgbs_excluded": len(corrupt_rgbs),
                "n_shift_paired": len(shifted_pairs),
            }
        except Exception as e:
            _log(f"ERROR: {e}")
            step_dict["status"] = "error"
        finally:
            step_dict["log"] = "\n".join(log_buffer)
            session[f"{step_key}_running"] = False
            _save_state()

    threading.Thread(target=_run, daemon=True).start()


def _show_data_validation(data_dir: Path):
    """Scan and display validation results for a prepared data directory."""

    with st.spinner("Scanning directory..."):
        images_dir = data_dir / "images"
        masks_dir = data_dir / "masks"

        has_images_dir = images_dir.exists()
        has_masks_dir = masks_dir.exists()

        imgs = []
        masks_list = []
        if has_images_dir:
            imgs = sorted(images_dir.glob("*.png"))
            if not imgs:
                imgs = sorted(images_dir.glob("*.jpg"))
        if has_masks_dir:
            masks_list = sorted(masks_dir.glob("*.png"))
            if not masks_list:
                masks_list = sorted(masks_dir.glob("*.jpg"))

    st.divider()

    # ── Directory structure checklist ─────────────────────────────
    st.markdown("#### Validation")
    checks = []
    checks.append(("images/ folder found" if has_images_dir else "images/ folder NOT FOUND",
                    "done" if has_images_dir else "pending"))
    checks.append(("masks/ folder found" if has_masks_dir else "masks/ folder NOT FOUND",
                    "done" if has_masks_dir else "pending"))
    checks.append((f"{len(imgs)} RGB images detected" if imgs else "No images found",
                    "done" if imgs else "pending"))
    checks.append((f"{len(masks_list)} mask images detected" if masks_list else "No masks found",
                    "done" if masks_list else "pending"))
    if imgs and masks_list:
        matched = len(imgs) == len(masks_list)
        checks.append((f"Image/mask count matched ({len(imgs)})" if matched
                        else f"MISMATCH: {len(imgs)} images vs {len(masks_list)} masks",
                        "done" if matched else "pending"))

    task_list(checks)

    # ── Stat cards ────────────────────────────────────────────────
    st.divider()
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("RGB Images", len(imgs))
    with c2:
        st.metric("Mask Images", len(masks_list))
    with c3:
        matched = len(imgs) == len(masks_list) and len(imgs) > 0
        st.metric("Status", "✓ Matched" if matched else "✗ Mismatch")
    with c4:
        try:
            r = subprocess.run(["du", "-sh", str(data_dir)], capture_output=True, text=True, timeout=10)
            st.metric("Disk Size", r.stdout.split()[0] if r.stdout else "?")
        except Exception:
            st.metric("Disk Size", "?")

    # ── Naming check ──────────────────────────────────────────────
    if imgs:
        names = [img.stem for img in imgs]
        try:
            nums = [int(n) for n in names]
            gaps = set(range(nums[0], nums[-1]+1)) - set(nums)
            if gaps:
                st.warning(f"Gaps in numbering: {sorted(gaps)[:10]}{'...' if len(gaps) > 10 else ''}")
            else:
                badge(f"✓ Sequential naming: {imgs[0].name} ... {imgs[-1].name}", "green")
        except ValueError:
            st.info("Non-numeric file names — skipping continuity check")

    # ── Preview ───────────────────────────────────────────────────
    if imgs:
        st.divider()
        st.markdown("#### Preview")
        n = len(imgs)
        idxs = sorted(set([0, n//4, n//2, 3*n//4, n-1]))
        idxs = [i for i in idxs if i < n]
        cols = st.columns(len(idxs))
        for i, idx in enumerate(idxs):
            with cols[i]:
                st.image(str(imgs[idx]), caption=imgs[idx].name, width=180)
                if masks_list and idx < len(masks_list):
                    st.image(str(masks_list[idx]), caption=f"mask: {masks_list[idx].name}", width=180)

    # ── Mark done or error ────────────────────────────────────────
    if imgs and masks_list and len(imgs) == len(masks_list):
        st.session_state["steps"]["data_prep"]["status"] = "done"
        st.session_state["steps"]["data_prep"]["result"] = {
            "n_images": len(imgs),
            "n_masks": len(masks_list),
            "data_dir": str(data_dir),
        }
        _save_state()
        st.divider()
        badge(f"✓ Data validated — {len(imgs)} images ready for upload", "green")
    else:
        st.session_state["steps"]["data_prep"]["status"] = "error"
        _save_state()
        st.error("Validation failed — check the issues above")


def _enumerate_local_keys(src_dir: Path) -> list:
    """List all files under src_dir as relative paths (used as S3 keys & cp targets)."""
    keys = []
    for p in src_dir.rglob("*"):
        if p.is_file() and p.name != ".DS_Store" and "__pycache__" not in p.parts:
            keys.append(str(p.relative_to(src_dir)))
    return sorted(keys)


def _s3_upload_dir_streaming(src_dir: str, s3_prefix: str, step_key: str = "upload"):
    """Stage 1: Upload local dir to S3 via aws s3 cp --recursive (multipart parallel).
    Streams progress to the dashboard log buffer."""
    cfg = st.session_state["config"]
    profile = cfg["s3_profile"]
    endpoint = cfg["s3_endpoint"]
    bucket = cfg["s3_bucket"]
    cmd = [
        "aws", "s3", "cp", "--recursive",
        "--profile", profile,
        "--endpoint-url", endpoint,
        "--exclude", ".DS_Store", "--exclude", "*/__pycache__/*",
        f"{src_dir.rstrip('/')}/",
        f"s3://{bucket}/{s3_prefix.rstrip('/')}/",
    ]
    start_local_stream(cmd, step_key)


def _pod_pull_from_s3_streaming(keys_file_local: str, s3_prefix: str,
                                pod_dest: str, step_key: str = "upload"):
    """Stage 2: SCP a key list to the pod, then xargs-parallel `aws s3 cp` per file.
    Avoids RunPod's S3 list-objects pagination bug (which breaks recursive cp on the pod)."""
    cfg = st.session_state["config"]
    profile = cfg["s3_profile"]
    endpoint = cfg["s3_endpoint"]
    bucket = cfg["s3_bucket"]
    alias = cfg["ssh_alias"]

    # First: scp keys file to pod
    rc = subprocess.run(
        ["scp", keys_file_local, f"{alias}:/tmp/_upload_keys.txt"],
        capture_output=True, text=True, timeout=30,
    ).returncode
    if rc != 0:
        st.error("Failed to copy key list to pod via scp")
        return

    # Then: ensure pod has aws CLI configured with the same profile (one-shot)
    creds_setup = (
        f"mkdir -p ~/.aws && "
        f"cat > ~/.aws/credentials <<EOF_CREDS\n"
        f"[{profile}]\n"
        f"aws_access_key_id = $(aws configure get aws_access_key_id --profile {profile} 2>/dev/null || echo MISSING)\n"
        f"aws_secret_access_key = $(aws configure get aws_secret_access_key --profile {profile} 2>/dev/null || echo MISSING)\n"
        f"EOF_CREDS\n"
        f"cat > ~/.aws/config <<EOF_CFG\n"
        f"[profile {profile}]\nregion = {cfg['s3_region']}\noutput = json\n"
        f"EOF_CFG\nchmod 600 ~/.aws/credentials"
    )
    # Read creds from local file and inline them — `aws configure get` doesn't
    # work over SSH because the pod has no creds yet. Better: read locally, send.
    creds_path = Path.home() / ".aws" / "credentials"
    if creds_path.exists():
        text = creds_path.read_text()
        m = re.search(rf'(?ms)^\[{re.escape(profile)}\][^\[]*', text)
        if m:
            block = m.group(0).strip()
            send_creds_cmd = (
                f"mkdir -p ~/.aws && "
                f"cat > ~/.aws/credentials <<'EOF'\n{block}\nEOF\n"
                f"cat > ~/.aws/config <<'EOF'\n[profile {profile}]\nregion = {cfg['s3_region']}\noutput = json\nEOF\n"
                f"chmod 600 ~/.aws/credentials"
            )
            ssh_run(send_creds_cmd, timeout=15)

    # Build the parallel-pull command
    pull_cmd = (
        f"set -e && "
        f"mkdir -p {pod_dest} && cd {pod_dest} && "
        f"echo '=== pulling $(wc -l < /tmp/_upload_keys.txt) files from s3://{bucket}/{s3_prefix}/ ===' && "
        f"time (cat /tmp/_upload_keys.txt | xargs -P 16 -I {{}} bash -c '"
        f"mkdir -p \"$(dirname \"$0\")\" && "
        f"aws s3 cp --quiet --profile {profile} --endpoint-url {endpoint} "
        f"\"s3://{bucket}/{s3_prefix}/$0\" \"$0\"' {{}}) && "
        f"echo '=== pull complete ==='"
    )
    start_ssh_stream(pull_cmd, step_key)


def _verify_pod_files(pod_dir: str, expected_total: int) -> tuple:
    """Stage 3: Count and integrity-check PNG files on the pod.
    Returns (ok, messages_list)."""
    rc, out, _ = ssh_run(
        f"cd {pod_dir} && python3 - <<'PYEOF'\n"
        "from PIL import Image\n"
        "from pathlib import Path\n"
        "n_total = 0\n"
        "bad = []\n"
        "for p in Path('.').rglob('*.png'):\n"
        "    n_total += 1\n"
        "    try:\n"
        "        with Image.open(p) as im: im.load()\n"
        "    except Exception as e:\n"
        "        bad.append(str(p))\n"
        "print(f'TOTAL_PNG: {n_total}')\n"
        "print(f'BROKEN: {len(bad)}')\n"
        "for b in bad[:10]: print(f'  bad: {b}')\n"
        "PYEOF",
        timeout=300,
    )
    msgs = out.strip().splitlines() if rc == 0 else [f"verify failed: {out}"]
    n_total = 0
    n_broken = 0
    for line in msgs:
        if line.startswith("TOTAL_PNG:"):
            try: n_total = int(line.split(":")[1].strip())
            except: pass
        elif line.startswith("BROKEN:"):
            try: n_broken = int(line.split(":")[1].strip())
            except: pass
    ok = (rc == 0 and n_broken == 0 and n_total >= max(1, expected_total))
    return ok, msgs


def _s3_cleanup(s3_prefix: str, keys: list, step_key: str = "upload"):
    """Stage 4: Delete uploaded keys from S3 (per-key parallel — avoids pagination bug)."""
    cfg = st.session_state["config"]
    bucket = cfg["s3_bucket"]
    profile = cfg["s3_profile"]
    endpoint = cfg["s3_endpoint"]

    keys_file = Path("/tmp") / "_s3_cleanup_keys.txt"
    keys_file.write_text("\n".join(f"{s3_prefix.rstrip('/')}/{k}" for k in keys) + "\n")

    cmd = [
        "bash", "-c",
        f"cat {keys_file} | xargs -P 16 -I {{}} aws s3api delete-object "
        f"--profile {profile} --endpoint-url {endpoint} --bucket {bucket} --key '{{}}' >/dev/null 2>&1 ; "
        f"echo '=== cleanup done ==='"
    ]
    start_local_stream(cmd, step_key)


def render_upload():
    page_header("upload", "Upload Data",
                "Local → S3 (multipart parallel) → Pod (per-key parallel) → Verify → Cleanup")

    if not deps_met("upload"):
        st.warning(f"Complete first: {', '.join(missing_deps('upload'))}")
        return

    cfg = st.session_state["config"]
    if not cfg.get("s3_creds_set") or not cfg.get("s3_bucket"):
        st.error("S3 not configured. Go to **Pod Config → S3 Storage** and save your credentials + bucket first.")
        return

    src_dir = cfg.get("local_data_dir", "")
    if not src_dir or not Path(src_dir).exists():
        st.error(f"Local source directory not found: `{src_dir}`. Re-run Data Prep first.")
        return

    src_path = Path(src_dir)
    s3_prefix = f"data/{cfg['dataset_name']}"
    pod_dest = _data_dir()
    alias = cfg["ssh_alias"]

    # ── Source/destination cards ──
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f'<div class="stat-card"><div class="stat-label">Source (local)</div>'
                    f'<div style="font-family:monospace;font-size:0.78rem;color:var(--text);margin-top:0.3rem;word-break:break-all;">{src_dir}</div></div>',
                    unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="stat-card"><div class="stat-label">Staging (S3)</div>'
                    f'<div style="font-family:monospace;font-size:0.78rem;color:var(--chart-blue);margin-top:0.3rem;word-break:break-all;">s3://{cfg["s3_bucket"]}/{s3_prefix}/</div></div>',
                    unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="stat-card"><div class="stat-label">Destination (pod)</div>'
                    f'<div style="font-family:monospace;font-size:0.78rem;color:var(--primary);margin-top:0.3rem;word-break:break-all;">{alias}:{pod_dest}</div></div>',
                    unsafe_allow_html=True)

    # ── Local file census ──
    keys = _enumerate_local_keys(src_path)
    n_files = len(keys)
    total_bytes = sum((src_path / k).stat().st_size for k in keys) if keys else 0

    sc1, sc2, sc3, sc4 = st.columns(4)
    sc1.metric("Files", f"{n_files:,}")
    sc2.metric("Size",  f"{total_bytes/1024/1024:.0f} MB")
    sc3.metric("S3 Profile", cfg["s3_profile"])
    sc4.metric("Bucket", cfg["s3_bucket"][:16] + ("…" if len(cfg["s3_bucket"]) > 16 else ""))

    st.divider()

    # ── Parse stage markers from live log so the checklist updates as script runs ──
    live_log = get_live_log("upload")
    result = st.session_state["steps"]["upload"].get("result", {})
    if live_log:
        if "[STAGE1_DONE]" in live_log: result["s3_upload"] = "done"
        elif "STAGE 1/4" in live_log:    result.setdefault("s3_upload", "running")
        if "[STAGE2_DONE]" in live_log: result["pod_pull"] = "done"
        elif "STAGE 2/4" in live_log:    result.setdefault("pod_pull", "running")
        if "[STAGE3_DONE]" in live_log: result["verify"] = "done"
        elif "STAGE 3/4" in live_log:    result.setdefault("verify", "running")
        if "[STAGE4_DONE]" in live_log: result["cleanup"] = "done"
        elif "STAGE 4/4" in live_log:    result.setdefault("cleanup", "running")
        st.session_state["steps"]["upload"]["result"] = result

    stage_status = {
        "s3_upload": result.get("s3_upload", "pending"),
        "pod_pull":  result.get("pod_pull",  "pending"),
        "verify":    result.get("verify",    "pending"),
        "cleanup":   result.get("cleanup",   "pending"),
    }
    task_list([
        (f"1. Upload local → S3 ({n_files} files)",       stage_status["s3_upload"]),
        (f"2. Pull S3 → pod (per-key parallel)",          stage_status["pod_pull"]),
        (f"3. Verify on pod (PNG integrity scan)",        stage_status["verify"]),
        (f"4. Cleanup S3 (delete staged objects)",         stage_status["cleanup"]),
    ])

    st.divider()

    # ── Buttons ──
    bc1, bc2, bc3, bc4, bc5 = st.columns([1, 1, 1, 1, 1])

    with bc1:
        if st.button("▶ Run Full Upload", type="primary",
                     disabled=is_step_running("upload") or n_files == 0,
                     help="Runs stages 1-4 sequentially via the local stream (≈ ~5 min)"):
            # Mark stages as pending and chain via a single shell script
            keys_file = Path("/tmp/_upload_keys.txt")
            keys_file.write_text("\n".join(keys) + "\n")
            # Run all 4 stages back-to-back as one bash invocation streamed locally
            cmd = ["bash", "-c", _build_full_upload_script(
                src_dir=src_dir, s3_prefix=s3_prefix, pod_dest=pod_dest,
                keys_file=str(keys_file), n_files=n_files,
            )]
            # Reset stage flags
            st.session_state["steps"]["upload"]["result"] = {
                "s3_upload": "running", "pod_pull": "pending",
                "verify": "pending", "cleanup": "pending",
            }
            start_local_stream(cmd, "upload")
            st.rerun()

    with bc2:
        if st.button("1. Upload→S3", disabled=is_step_running("upload") or n_files == 0):
            _s3_upload_dir_streaming(src_dir, s3_prefix)
            st.session_state["steps"]["upload"]["result"]["s3_upload"] = "running"
            st.rerun()

    with bc3:
        if st.button("2. Pull→Pod", disabled=is_step_running("upload") or n_files == 0,
                     help="Run after stage 1 completes"):
            keys_file = Path("/tmp/_upload_keys.txt")
            keys_file.write_text("\n".join(keys) + "\n")
            _pod_pull_from_s3_streaming(str(keys_file), s3_prefix, pod_dest)
            st.session_state["steps"]["upload"]["result"]["pod_pull"] = "running"
            st.rerun()

    with bc4:
        if st.button("3. Verify"):
            with st.spinner("Scanning files on pod..."):
                ok, msgs = _verify_pod_files(pod_dest, n_files)
            st.session_state["steps"]["upload"]["result"]["verify"] = "done" if ok else "error"
            _save_state()
            (st.success if ok else st.error)("\n".join(msgs))

    with bc5:
        if st.button("4. Cleanup S3", help="Delete the staged S3 objects (only do this AFTER verify ✓)"):
            _s3_cleanup(s3_prefix, keys)
            st.session_state["steps"]["upload"]["result"]["cleanup"] = "running"
            st.rerun()

    rc1, _ = st.columns([1, 5])
    with rc1:
        if st.button("↻ Reset stage flags", key="reset_upload"):
            reset_step("upload")
            st.rerun()

    show_log("upload")

    # ── Final state if all 4 stages complete ──
    all_done = all(stage_status[s] == "done" for s in ("s3_upload", "pod_pull", "verify", "cleanup"))
    if all_done and st.session_state["steps"]["upload"]["status"] != "done":
        st.session_state["steps"]["upload"]["status"] = "done"
        _save_state()
    if st.session_state["steps"]["upload"]["status"] == "done":
        badge(f"✓ All Files Transferred ({n_files} files)", "green")


def _build_full_upload_script(src_dir: str, s3_prefix: str, pod_dest: str,
                              keys_file: str, n_files: int) -> str:
    """Generate one bash script that runs the upload stages sequentially.

    On RunPod, the S3 bucket IS the pod's /workspace volume — meaning Stage 1
    (local→S3) already populates the pod, Stage 2 (pull) is a no-op, and
    Stage 4 (cleanup) would delete the very files we just uploaded. So when
    `s3_is_pod_volume` is True (the default for RunPod), we skip stages 2 & 4.
    """
    cfg = st.session_state["config"]
    bucket = cfg["s3_bucket"]
    profile = cfg["s3_profile"]
    endpoint = cfg["s3_endpoint"]
    alias = cfg["ssh_alias"]
    is_volume = cfg.get("s3_is_pod_volume", True)

    if is_volume:
        # Volume-backed bucket: skip pull (Stage 2) and cleanup (Stage 4).
        return f'''
set -e
echo "================ STAGE 1/4 — local → S3 (= pod /workspace) ($n_files files) ================"
aws s3 cp --recursive --profile {profile} --endpoint-url {endpoint} \\
    --exclude ".DS_Store" --exclude "*/__pycache__/*" \\
    "{src_dir.rstrip('/')}/" "s3://{bucket}/{s3_prefix}/"
echo "[STAGE1_DONE]"

echo "================ STAGE 2/4 — SKIPPED (S3 bucket IS pod volume) ================"
echo "[STAGE2_DONE]"

echo "================ STAGE 3/4 — verify on pod ================"
ssh {alias} "cd {pod_dest} && python3 -c \\"
from PIL import Image
from pathlib import Path
n=0; bad=[]
for p in Path('.').rglob('*.png'):
    n+=1
    try:
        with Image.open(p) as im: im.load()
    except Exception as e:
        bad.append(str(p))
print(f'TOTAL_PNG: {{n}}')
print(f'BROKEN: {{len(bad)}}')
for b in bad[:10]: print(f'  bad: {{b}}')
\\""
echo "[STAGE3_DONE]"

echo "================ STAGE 4/4 — SKIPPED (cleanup would DELETE pod data) ================"
echo "[STAGE4_DONE]"
echo "================ ALL DONE ================"
'''.strip()

    # Standalone S3 (not a pod volume) — full 4-stage with pull + cleanup
    return f'''
set -e
echo "================ STAGE 1/4 — local → S3 ($n_files files) ================"
aws s3 cp --recursive --profile {profile} --endpoint-url {endpoint} \\
    --exclude ".DS_Store" --exclude "*/__pycache__/*" \\
    "{src_dir.rstrip('/')}/" "s3://{bucket}/{s3_prefix}/"
echo "[STAGE1_DONE]"

echo "================ STAGE 2/4 — S3 → pod (per-key parallel) ================"
scp {keys_file} {alias}:/tmp/_upload_keys.txt
ssh {alias} 'mkdir -p ~/.aws'
awk -v p="{profile}" 'BEGIN{{f=0}} /^\\[/{{f=($0=="["p"]")}} f{{print}}' ~/.aws/credentials | \\
    ssh {alias} "cat > ~/.aws/credentials && chmod 600 ~/.aws/credentials"
ssh {alias} "cat > ~/.aws/config <<EOF
[profile {profile}]
region = {cfg['s3_region']}
output = json
EOF"
ssh {alias} 'AWS_BIN=$(command -v aws || true); \\
    if [ -z "$AWS_BIN" ]; then \\
        pip install -q --break-system-packages awscli 2>/dev/null || \\
        pip install -q --user --break-system-packages awscli; \\
        AWS_BIN=$(command -v aws || echo /usr/local/bin/aws); \\
    fi; \\
    "$AWS_BIN" --version'
ssh {alias} 'AWS_BIN=$(command -v aws || echo /usr/local/bin/aws); \\
    mkdir -p {pod_dest} && cd {pod_dest} && \\
    cat /tmp/_upload_keys.txt | xargs -P 16 -I KEY bash -c "\\
        mkdir -p \\$(dirname KEY) && \\
        $AWS_BIN s3 cp --quiet --profile {profile} --endpoint-url {endpoint} \\
            s3://{bucket}/{s3_prefix}/KEY KEY"'
echo "[STAGE2_DONE]"

echo "================ STAGE 3/4 — verify on pod ================"
ssh {alias} "cd {pod_dest} && python3 -c \\"
from PIL import Image
from pathlib import Path
n=0; bad=[]
for p in Path('.').rglob('*.png'):
    n+=1
    try:
        with Image.open(p) as im: im.load()
    except Exception as e:
        bad.append(str(p))
print(f'TOTAL_PNG: {{n}}')
print(f'BROKEN: {{len(bad)}}')
for b in bad[:10]: print(f'  bad: {{b}}')
\\""
echo "[STAGE3_DONE]"

echo "================ STAGE 4/4 — S3 cleanup ================"
sed 's|^|{s3_prefix}/|' {keys_file} | xargs -P 16 -I KEY \\
    aws s3api delete-object --profile {profile} --endpoint-url {endpoint} \\
        --bucket {bucket} --key KEY > /dev/null
echo "[STAGE4_DONE]"
echo "================ ALL DONE ================"
'''.strip()


def render_pod_setup():
    page_header("server", "Pod Setup", "Initialize RunPod environment and dependencies")

    if not deps_met("pod_setup"):
        st.warning(f"Complete first: {', '.join(missing_deps('pod_setup'))}")
        return

    status = st.session_state["steps"]["pod_setup"]["status"]

    # Task checklist
    if status == "not_started":
        tasks = [
            ("Install system packages", "pending"),
            ("Build COLMAP with CUDA", "pending"),
            ("Clone gaussian-splatting", "pending"),
            ("Install Python dependencies", "pending"),
            ("Verify GPU access", "pending"),
        ]
    elif status == "running":
        log = get_live_log("pod_setup")
        tasks = [
            ("Install system packages",     "done" if "[1/5]" in log else ("running" if "[0/5]" in log else "pending")),
            ("Build COLMAP with CUDA",       "done" if "[2/5]" in log else ("running" if "[1/5]" in log else "pending")),
            ("Clone gaussian-splatting",     "done" if "[3/5]" in log else ("running" if "[2/5]" in log else "pending")),
            ("Install Python dependencies",  "done" if "[4/5]" in log else ("running" if "[3/5]" in log else "pending")),
            ("Verify GPU access",            "done" if "[5/5]" in log else ("running" if "[4/5]" in log else "pending")),
        ]
    else:
        d = "done" if status == "done" else "pending"
        tasks = [(n, d) for n in [
            "Install system packages", "Build COLMAP with CUDA",
            "Clone gaussian-splatting", "Install Python dependencies", "Verify GPU access"
        ]]

    task_list(tasks)

    st.divider()

    c1, c2 = st.columns(2)
    with c1: skip_colmap = st.checkbox("Skip COLMAP build")
    with c2: skip_gsplat = st.checkbox("Skip gaussian-splatting build")

    bc1, bc2, bc3, _ = st.columns([1, 1, 1, 1])
    with bc1:
        if st.button("📥 Git Pull / Clone", disabled=is_step_running("pod_setup"),
                     help="Pulls latest if repo exists; clones from GitHub if missing"):
            cfg = st.session_state["config"]
            base_url = cfg.get("repo_url", "https://github.com/ananthakrishnanp/forest3dgs.git")
            pat = cfg.get("github_pat", "").strip()
            # Embed PAT in clone URL if set: https://<TOKEN>@github.com/...
            if pat and base_url.startswith("https://github.com"):
                auth_url = base_url.replace("https://github.com", f"https://{pat}@github.com")
            else:
                auth_url = base_url
            # Print a redacted version for logs
            safe_url = re.sub(r"https://[^@]+@", "https://***@", auth_url)
            repo_path = _rpath("forest_3dgs")
            workspace = cfg["remote_workspace"]
            cmd = (
                f"if [ -d {repo_path}/.git ]; then "
                f"  echo '== git pull =='; cd {repo_path} && git pull 2>&1; "
                f"else "
                f"  echo '== git clone {safe_url} =='; "
                f"  cd {workspace} && git clone {auth_url} forest_3dgs 2>&1 && "
                f"  cd forest_3dgs && chmod +x scripts/*.sh 2>/dev/null && "
                f"  git remote set-url origin {base_url}; "  # strip token from remote
                f"fi && echo 'OK' && ls {repo_path}/scripts/ | head -5"
            )
            with st.spinner("Pulling/cloning forest_3dgs on pod..."):
                rc, out, err = ssh_run(cmd, timeout=60)
            # Redact PAT from output before displaying
            display_out = out.replace(pat, "***") if pat else out
            display_err = err.replace(pat, "***") if pat else err
            if rc == 0 and "OK" in out:
                if "git clone" in out:
                    st.success("✓ Cloned forest_3dgs to pod")
                else:
                    st.success("✓ Pulled latest forest_3dgs")
                with st.expander("Repo state"):
                    st.code(display_out, language="text")
            else:
                if "could not read Username" in display_out or "could not read Username" in display_err:
                    st.error("Repo is private — set a GitHub PAT in **Pod Config → GitHub repo** then retry.")
                else:
                    st.error(f"Failed: {(display_err or display_out)[:300]}")
    with bc2:
        if st.button("▶ Run Setup", type="primary", disabled=is_step_running("pod_setup")):
            flags = ""
            if skip_colmap: flags += " --skip-colmap"
            if skip_gsplat: flags += " --skip-gsplat"
            start_ssh_stream(f"bash {_rpath('forest_3dgs/scripts/setup_runpod.sh')}{flags}", "pod_setup")
            st.rerun()
    with bc3:
        if st.button("↻ Reset", key="reset_setup"):
            reset_step("pod_setup")
            st.rerun()

    show_log("pod_setup")


def render_colmap():
    page_header("map", "COLMAP", "Structure from Motion reconstruction")

    if not deps_met("colmap"):
        st.warning(f"Complete first: {', '.join(missing_deps('colmap'))}")
        return

    status = st.session_state["steps"]["colmap"]["status"]

    # Task checklist
    if status == "not_started":
        tasks = [("Feature extraction", "pending"), ("Feature matching", "pending"),
                 ("Sparse reconstruction", "pending"), ("Export to TXT", "pending")]
    elif status == "running":
        log = get_live_log("colmap")
        tasks = [
            ("Feature extraction",    "done" if "[2/4]" in log else ("running" if "[1/4]" in log else "pending")),
            ("Feature matching",      "done" if "[3/4]" in log else ("running" if "[2/4]" in log else "pending")),
            ("Sparse reconstruction", "done" if "[4/4]" in log else ("running" if "[3/4]" in log else "pending")),
            ("Export to TXT",         "running" if "[4/4]" in log else "pending"),
        ]
    else:
        d = "done" if status == "done" else "pending"
        tasks = [(n, d) for n in ["Feature extraction", "Feature matching", "Sparse reconstruction", "Export to TXT"]]

    task_list(tasks)

    st.divider()

    # Check for existing COLMAP artifacts
    data_dir = _data_dir()
    rc, out, _ = ssh_run(
        f'echo "db:$(test -f {data_dir}/database.db && echo yes || echo no),'
        f'sparse:$(test -d {data_dir}/sparse/0 && echo yes || echo no)"',
        timeout=10,
    )
    has_previous = "db:yes" in out or "sparse:yes" in out
    if has_previous and status == "not_started":
        st.warning("Previous COLMAP output detected (`database.db` / `sparse/`). "
                    "Use **Clean & Run** to remove old files first, or **Run COLMAP** to attempt in-place.")

    bc1, bc2, bc3, _ = st.columns([1, 1, 1, 1])
    with bc1:
        if st.button("▶ Run COLMAP", type="primary", disabled=is_step_running("colmap")):
            # tee colmap stdout/stderr to <data_dir>/colmap.log for the record
            start_ssh_stream(
                f"set -o pipefail; bash {_rpath('forest_3dgs/scripts/run_colmap.sh')} {data_dir} 2>&1 | tee {data_dir}/colmap.log",
                "colmap")
            st.rerun()
    with bc2:
        if st.button("🧹 Clean & Run", disabled=is_step_running("colmap")):
            clean_cmd = (
                f"set -o pipefail; "
                f"rm -rf {data_dir}/database.db {data_dir}/sparse {data_dir}_undistorted && "
                f"echo 'Cleaned previous COLMAP output.' && "
                f"bash {_rpath('forest_3dgs/scripts/run_colmap.sh')} {data_dir} 2>&1 | tee {data_dir}/colmap.log"
            )
            start_ssh_stream(clean_cmd, "colmap")
            st.rerun()
    with bc3:
        if st.button("↻ Reset", key="reset_colmap"):
            reset_step("colmap")
            st.rerun()

    show_log("colmap")

    if status == "done":
        log = st.session_state["steps"]["colmap"]["log"]
        m = re.search(r'Registered cameras:\s*(\d+)\s*/\s*(\d+)', log)
        if m:
            reg, total = int(m.group(1)), int(m.group(2))
            c1, c2, c3 = st.columns(3)
            c1.metric("Registered", f"{reg}/{total}")
            c2.metric("Registration Rate", f"{100*reg/total:.1f}%")
            c3.metric("Status", "Complete")


def render_undistort():
    page_header("aperture", "Undistort", "OPENCV to PINHOLE camera model conversion")

    if not deps_met("undistort"):
        st.warning(f"Complete first: {', '.join(missing_deps('undistort'))}")
        return

    status = st.session_state["steps"]["undistort"]["status"]
    if status == "not_started":
        tasks = [("Load camera parameters", "pending"), ("Compute undistortion maps", "pending"),
                 ("Apply undistortion", "pending"), ("Export corrected images", "pending")]
    elif status == "done":
        tasks = [("Load camera parameters", "done"), ("Compute undistortion maps", "done"),
                 ("Apply undistortion", "done"), ("Export corrected images", "done")]
    else:
        tasks = [("Load camera parameters", "running"), ("Compute undistortion maps", "pending"),
                 ("Apply undistortion", "pending"), ("Export corrected images", "pending")]

    task_list(tasks)

    st.divider()
    data_dir = _data_dir()

    bc1, bc2, _ = st.columns([1, 1, 2])
    with bc1:
        if st.button("▶ Run Undistort", type="primary", disabled=is_step_running("undistort")):
            cmd = (
                # 1. Capture the distorted (OPENCV) cameras.txt BEFORE colmap
                #    image_undistorter overwrites sparse/0 with PINHOLE — we
                #    need the distortion params to undistort the masks too.
                f"set -e && "
                f"echo '=== [1/5] capture distorted cameras for mask undistortion ===' && "
                f"mkdir -p {data_dir}/sparse/0/txt_distorted && "
                f"colmap model_converter "
                f"  --input_path {data_dir}/sparse/0 "
                f"  --output_path {data_dir}/sparse/0/txt_distorted "
                f"  --output_type TXT && "

                # 2. Run image_undistorter on RGB (existing behavior)
                f"echo '=== [2/5] undistort RGB images ===' && "
                f"colmap image_undistorter "
                f"  --image_path {data_dir}/images "
                f"  --input_path {data_dir}/sparse/0 "
                f"  --output_path {data_dir}_undistorted "
                f"  --output_type COLMAP && "

                # 3. Export the new PINHOLE cameras.txt (needed by undistort_masks.py)
                f"echo '=== [3/5] export PINHOLE cameras.txt ===' && "
                f"mkdir -p {data_dir}_undistorted/sparse/txt && "
                f"colmap model_converter "
                f"  --input_path {data_dir}_undistorted/sparse "
                f"  --output_path {data_dir}_undistorted/sparse/txt "
                f"  --output_type TXT && "

                # 4. Undistort masks with same transform — NEAREST resampling
                #    keeps discrete class IDs sharp (no bilinear blending).
                f"echo '=== [4/5] undistort masks (nearest-neighbor) ===' && "
                f"python3 {_rpath('forest_3dgs/scripts/undistort_masks.py')} "
                f"  --masks_dir {data_dir}/masks "
                f"  --distorted_cameras {data_dir}/sparse/0/txt_distorted/cameras.txt "
                f"  --pinhole_cameras {data_dir}_undistorted/sparse/txt/cameras.txt "
                f"  --output_dir {data_dir}/masks_undistorted && "

                # 5. Promote undistorted RGB + sparse to canonical paths
                f"echo '=== [5/5] finalize ===' && "
                f"cp -r {data_dir}_undistorted/sparse/* {data_dir}/sparse/0/ && "
                f"cp -r {data_dir}_undistorted/images/* {data_dir}/images/ 2>/dev/null || true; "
                f"mkdir -p {data_dir}/sparse/0/txt && "
                f"colmap model_converter "
                f"  --input_path {data_dir}/sparse/0 "
                f"  --output_path {data_dir}/sparse/0/txt "
                f"  --output_type TXT && "
                f"echo '=== Undistort complete (RGB + masks aligned in PINHOLE space) ===' && "
                f"head -4 {data_dir}/sparse/0/txt/cameras.txt && "
                f"echo 'undistorted masks: ' && "
                f"ls {data_dir}/masks_undistorted/*.png 2>/dev/null | wc -l"
            )
            start_ssh_stream(cmd, "undistort")
            st.rerun()
    with bc2:
        if st.button("↻ Reset", key="reset_undistort"):
            reset_step("undistort")
            st.rerun()

    show_log("undistort")

    if status == "done":
        badge("✓ Camera model converted to PINHOLE", "green")


def render_train():
    page_header("sparkles", "Train 3DGS", "Train 3D Gaussian Splatting model")

    if not deps_met("train"):
        st.warning(f"Complete first: {', '.join(missing_deps('train'))}")
        return

    cfg = st.session_state["config"]
    iters = cfg["training_iters"]
    status = st.session_state["steps"]["train"]["status"]
    metrics = st.session_state.get("train_metrics", [])

    # Training badge
    if status == "running":
        badge("● Training", "blue")

    # Metric cards
    current_iter = metrics[-1]["iteration"] if metrics else 0
    current_loss = metrics[-1]["L1"] if metrics else 0.0
    current_psnr = metrics[-1]["PSNR"] if metrics else 0.0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Iteration", f"{current_iter:,}" if current_iter else "—", f"/ {iters:,}")
    c2.metric("PSNR", f"{current_psnr:.2f}" if current_psnr else "—")
    c3.metric("L1 Loss", f"{current_loss:.5f}" if current_loss else "—")
    c4.metric("GPU", "RTX PRO 6000")

    # Progress bar
    if iters > 0:
        progress = min(current_iter / iters, 1.0)
        st.progress(progress)
        pct = progress * 100
        st.caption(f"{pct:.1f}% complete")

    st.divider()

    bc1, bc2, bc3, _ = st.columns([1, 1, 1, 1])
    with bc1:
        label = "Resume Training" if current_iter > 0 and status != "running" else "Start Training"
        if status == "running":
            if st.button("⬛ Stop Training", type="secondary"):
                ssh_run(f"pkill -f 'train.py.*{_model_dir()}'")
                st.session_state["steps"]["train"]["status"] = "error"
                st.session_state[f"train_running"] = False
                st.rerun()
        else:
            if st.button(f"▶ {label}", type="primary", disabled=is_step_running("train")):
                st.session_state["train_metrics"] = []
                # tee stdout+stderr to <model_dir>/train.log on the pod so the
                # full per-iter PSNR/Loss trace survives the dashboard's
                # 5000-line in-memory log buffer. pipefail preserves Inria's
                # exit code through the tee pipe.
                log_path = f"{_model_dir()}/train.log"
                cmd = (
                    f"set -o pipefail; mkdir -p {_model_dir()} && "
                    f"cd {_rpath('gaussian-splatting')} && python3 train.py "
                    f"-s {_data_dir()} -m {_model_dir()} "
                    f"--iterations {iters} "
                    f"--densify_from_iter 500 --densify_until_iter 15000 "
                    f"--densification_interval 100 --opacity_reset_interval 3000 "
                    f"--densify_grad_threshold 0.0002 --lambda_dssim 0.2 "
                    f"--sh_degree 3 --eval 2>&1 | tee {log_path}"
                )
                start_ssh_stream(cmd, "train")
                st.rerun()
    with bc2:
        if st.button("↻ Reset", key="reset_train"):
            reset_step("train")
            st.rerun()

    show_log("train")

    # Charts
    if metrics and len(metrics) > 1:
        st.divider()
        import pandas as pd
        df = pd.DataFrame(metrics)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### PSNR")
            st.line_chart(df.set_index("iteration")["PSNR"], color="#3ecf8e")
        with c2:
            st.markdown("#### L1 Loss")
            st.line_chart(df.set_index("iteration")["L1"], color="#5b8def")


def _filtered_ply_path():
    return f"{_output_dir()}/filtered_point_cloud.ply"


def render_filter():
    page_header("zap", "Filter Gaussians", "Crop to tree region — removes stray floaters while preserving thin structures")

    if not deps_met("filter"):
        st.warning(f"Complete first: {', '.join(missing_deps('filter'))}")
        return

    status = st.session_state["steps"]["filter"]["status"]

    # ── Fetch current model stats (quick) ────────────────────────
    rc, stats_out, _ = ssh_run(
        f"python3 -c \""
        f"from plyfile import PlyData; import numpy as np; "
        f"v=PlyData.read('{_ply_path()}')['vertex']; "
        f"xyz=np.column_stack([v['x'],v['y'],v['z']]); "
        f"o=1/(1+np.exp(-v['opacity'])); "
        f"core=xyz[o>0.5]; "
        f"print(len(v.data), round(o.mean(),3), "
        f"round(core[:,0].min(),1), round(core[:,0].max(),1), "
        f"round(core[:,1].min(),1), round(core[:,1].max(),1), "
        f"round(core[:,2].min(),1), round(core[:,2].max(),1), "
        f"int((o>0.5).sum()))\"",
        timeout=30,
    )

    if rc == 0 and stats_out.strip():
        parts = stats_out.strip().split()
        if len(parts) >= 9:
            n_total = int(parts[0])
            sc1, sc2, sc3 = st.columns(3)
            sc1.metric("Total Gaussians", f"{n_total:,}")
            sc2.metric("High-opacity core", f"{int(parts[8]):,}")
            sc3.metric("Spatial extent (X)", f"{parts[2]} to {parts[3]}")

    st.divider()

    # ── Filter mode ──────────────────────────────────────────────
    st.markdown("**Auto Crop** — detects the dense tree core and removes distant floaters. "
                "Preserves all Gaussians inside the box (including thin leaves).")

    with st.expander("Crop Parameters", expanded=(status == "not_started")):
        c1, c2 = st.columns(2)
        with c1:
            pct_lo = st.slider("Lower percentile", 1, 20, 5, 1,
                               help="Lower bound percentile on core points")
            padding = st.slider("Padding (scene units)", 0.0, 10.0, 0.2, 0.1,
                                help="Extra margin around the detected box "
                                     "(0.2 = tight tree-only crop; 2.0 = old "
                                     "loose default that swept in ground)")
        with c2:
            pct_hi = st.slider("Upper percentile", 80, 99, 95, 1,
                               help="Upper bound percentile on core points")
            use_knn = st.checkbox("Also run KNN outlier removal", value=False,
                                  help="Remove isolated points inside the box")

    with st.expander("Advanced — Manual bbox / Legacy filters", expanded=False):
        manual_bbox_str = st.text_input(
            "Manual bbox (x_min,x_max,y_min,y_max,z_min,z_max)",
            value="", help="Leave empty to use auto-detection")
        st.caption("Legacy filters (applied after bbox crop):")
        lc1, lc2 = st.columns(2)
        with lc1:
            legacy_opacity = st.number_input("Min opacity", value=0.0, min_value=0.0, max_value=0.9,
                                             step=0.01, help="0 = disabled")
        with lc2:
            legacy_scale = st.number_input("Max scale", value=0.0, min_value=0.0, max_value=5.0,
                                           step=0.05, help="0 = disabled")

    # ── Action buttons ───────────────────────────────────────────
    bc1, bc2, bc3, _ = st.columns([1, 1, 1, 1])
    with bc1:
        if st.button("▶ Auto Crop to Tree", type="primary", disabled=is_step_running("filter")):
            # Build command
            cmd_parts = [
                f"python3 {_rpath('forest_3dgs/scripts/filter_gaussians.py')}",
                f"--ply {_ply_path()}",
                f"--output {_filtered_ply_path()}",
                f"--report {_output_dir()}/filter_report.json",
            ]
            if manual_bbox_str.strip():
                cmd_parts.append(f"--bbox {manual_bbox_str.strip()}")
            else:
                cmd_parts.append("--auto_bbox")
                cmd_parts.append(f"--percentile_lo {pct_lo}")
                cmd_parts.append(f"--percentile_hi {pct_hi}")
                cmd_parts.append(f"--padding {padding}")

            if legacy_opacity > 0:
                cmd_parts.append(f"--opacity_min {legacy_opacity}")
            if legacy_scale > 0:
                cmd_parts.append(f"--scale_max {legacy_scale}")
            if use_knn:
                cmd_parts.append("--with_outlier")

            cmd = " ".join(cmd_parts)
            start_ssh_stream(cmd, "filter")
            st.rerun()
    with bc2:
        if st.button("✓ Skip Filter", help="Use unfiltered PLY for label lifting"):
            st.session_state["steps"]["filter"]["status"] = "done"
            st.session_state["steps"]["filter"]["result"] = {"skipped": True}
            _save_state()
            st.rerun()
    with bc3:
        if st.button("↻ Reset", key="reset_filter"):
            reset_step("filter")
            st.rerun()

    show_log("filter")

    # ── Show results ─────────────────────────────────────────────
    if status == "done":
        rc, report_out, _ = ssh_run(f"cat {_output_dir()}/filter_report.json 2>/dev/null")
        if rc == 0 and report_out.strip():
            try:
                report = json.loads(report_out.strip())
                st.divider()
                st.markdown("#### Results")
                r1, r2, r3, r4 = st.columns(4)
                r1.metric("Before", f"{report.get('original',0):,}")
                r2.metric("After", f"{report.get('filtered',0):,}")
                r3.metric("Removed", f"{report.get('removed_pct',0)}%")
                r4.metric("Time", f"{report.get('elapsed_s',0)}s")

                # Show detected bbox if auto mode
                bbox_info = report.get("auto_bbox_info")
                if bbox_info:
                    bbox_vals = report.get("bbox", [])
                    if len(bbox_vals) == 6:
                        st.caption(
                            f"Detected box: X[{bbox_vals[0]:.1f}, {bbox_vals[1]:.1f}] "
                            f"Y[{bbox_vals[2]:.1f}, {bbox_vals[3]:.1f}] "
                            f"Z[{bbox_vals[4]:.1f}, {bbox_vals[5]:.1f}]"
                        )
            except json.JSONDecodeError:
                pass
        badge("✓ Filtered PLY ready for label lifting", "green")


def render_label_lift():
    page_header("tag", "Label Lifting", "Lift 2D segmentation masks to 3D Gaussian attributes")

    if not deps_met("label_lift"):
        st.warning(f"Complete first: {', '.join(missing_deps('label_lift'))}")
        return

    status = st.session_state["steps"]["label_lift"]["status"]

    # Decide which PLY to use: filtered if available, else raw
    filter_skipped = st.session_state["steps"]["filter"]["result"].get("skipped", False)
    if filter_skipped:
        lift_ply = _ply_path()
        badge("Using unfiltered PLY (filter was skipped)", "yellow")
    else:
        lift_ply = _filtered_ply_path()
        badge("Using filtered PLY", "blue")

    if status == "not_started":
        tasks = [("Load segmentation masks", "pending"), ("Project labels to 3D", "pending"),
                 ("Assign Gaussian attributes", "pending"), ("Export labeled model", "pending")]
    elif status == "done":
        tasks = [("Load segmentation masks", "done"), ("Project labels to 3D", "done"),
                 ("Assign Gaussian attributes", "done"), ("Export labeled model", "done")]
    else:
        tasks = [("Load segmentation masks", "running"), ("Project labels to 3D", "pending"),
                 ("Assign Gaussian attributes", "pending"), ("Export labeled model", "pending")]

    task_list(tasks)

    # ── Tunables (defaults = OG behavior; opt-in to enhancements) ──────
    with st.expander("Lifting parameters", expanded=False):
        st.caption(
            "**Defaults = original simple depth-buffered voting** (no kNN, no dilate, no kernel — "
            "the OG behavior). Use these when masks are aligned correctly (data-prep "
            "shift-pairing + undistortion). Bump dilate/kernel/kNN only if you see "
            "residual misalignment artifacts."
        )
        tc1, tc2 = st.columns(2)
        with tc1:
            mask_dilate = st.slider("Mask dilation (px)", 0, 5, 0,
                help="0 = off (OG). Workaround for residual mask-RGB drift.")
            vote_kernel = st.selectbox("Vote kernel (NxN majority)", [1, 3, 5], index=1,
                help="Tuned default = 3. 1 = single-pixel; 3-5 absorbs sub-pixel drift.")
            knn_smooth = st.slider("3D kNN smoothing (k)", 0, 32, 12,
                help="Tuned default = 12. Fills canopy/trunk interior "
                     "Gaussians that never got direct votes. 0 = off.")
        with tc2:
            depth_margin = st.slider("Depth margin", 1.0, 15.0, 10.0, step=0.5,
                help="Tuned default = 10. Higher = more lenient depth test "
                     "(rescues thin branches). OG was 3.0.")
            min_votes = st.number_input("Min votes per Gaussian", 1, 20, 2,
                help="Tuned default = 2. Below this → unmapped (then kNN fills).")
            knn_radius = st.number_input("kNN max radius (scene units, 0 = unlimited)",
                value=0.03, min_value=0.0, max_value=100.0, step=0.01,
                help="Tuned default = 0.03. Caps kNN propagation to prevent "
                     "label bleed across the scene. 0 = unlimited (unsafe).")

    # Auto-detect undistorted masks on the pod and prefer them
    rc, mu_check, _ = ssh_run(
        f"test -d {_data_dir()}/masks_undistorted && "
        f"ls {_data_dir()}/masks_undistorted/*.png 2>/dev/null | wc -l || echo 0",
        timeout=10,
    )
    n_und = int(mu_check.strip()) if mu_check.strip().isdigit() else 0
    if n_und > 0:
        masks_dir_remote = f"{_data_dir()}/masks_undistorted"
        st.success(f"✓ Using undistorted masks ({n_und} files at `masks_undistorted/`)")
    else:
        masks_dir_remote = f"{_data_dir()}/masks"
        st.warning("⚠ Using legacy distorted masks (Undistort step didn't produce `masks_undistorted/`). "
                    "Re-run Undistort, or bump dilate/kernel to compensate.")

    st.divider()

    bc1, bc2, _ = st.columns([1, 1, 2])
    with bc1:
        if st.button("▶ Run Label Lifting", type="primary", disabled=is_step_running("label_lift")):
            # tee lift stdout/stderr to <output_dir>/lift.log for the record
            cmd = (
                f"set -o pipefail; mkdir -p {_output_dir()} && "
                f"python3 {_rpath('forest_3dgs/scripts/lift_tree01.py')} "
                f"--ply {lift_ply} "
                f"--colmap_dir {_data_dir()}/sparse/0/txt "
                f"--masks_dir {masks_dir_remote} "
                f"--images_dir {_data_dir()}/images "
                f"--output_dir {_output_dir()} --device cuda "
                f"--mask_dilate {mask_dilate} "
                f"--vote_kernel {vote_kernel} "
                f"--depth_margin {depth_margin} "
                f"--min_votes {min_votes} "
                f"--knn_smooth {knn_smooth} "
                f"--knn_radius {knn_radius} 2>&1 | tee {_output_dir()}/lift.log"
            )
            start_ssh_stream(cmd, "label_lift")
            st.rerun()
    with bc2:
        if st.button("↻ Reset", key="reset_lift"):
            reset_step("label_lift")
            st.rerun()

    show_log("label_lift")

    # ── Label metrics ────────────────────────────────────────────
    if status == "done":
        rc, out, _ = ssh_run(f"cat {_output_dir()}/lift_results.json 2>/dev/null")
        if rc == 0 and out.strip():
            try:
                results = json.loads(out.strip())
                sem = results.get("semantic", {})
                dist = results.get("label_distribution", {})

                st.divider()
                st.markdown("#### Metrics")

                # Summary cards
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("mIoU", f"{sem.get('miou', 0):.3f}")
                m2.metric("Pixel Accuracy", f"{sem.get('pixel_accuracy', 0):.1%}")
                m3.metric("Matched Views", sem.get("matched_pairs", "?"))
                m4.metric("Time", f"{results.get('elapsed_s', 0):.0f}s")

                # Per-class IoU
                st.markdown("#### Per-Class IoU")
                per_class = sem.get("per_class_iou", {})
                iou_cols = st.columns(len(per_class)) if per_class else []
                colors = {"background": "🟤", "trunk": "🟫", "leaves": "🟢"}
                for i, (cls, iou) in enumerate(per_class.items()):
                    with iou_cols[i]:
                        icon = colors.get(cls, "⬜")
                        st.metric(f"{icon} {cls.title()}", f"{iou:.3f}")
                        st.progress(min(iou, 1.0))

                # Label distribution chart
                if dist:
                    st.markdown("#### Label Distribution")
                    import pandas as pd
                    total = sum(dist.values())
                    df = pd.DataFrame([
                        {"Class": k.title(), "Count": v, "Percent": f"{v/total*100:.1f}%"}
                        for k, v in dist.items()
                    ])
                    st.bar_chart(df.set_index("Class")["Count"])
                    st.dataframe(df, hide_index=True, use_container_width=True)

            except json.JSONDecodeError:
                pass


def _list_trained_datasets():
    """Return list of dataset names under /workspace/outputs that contain at
    least one .ply file. Used by the viewer to switch between trained datasets."""
    workspace = st.session_state["config"]["remote_workspace"]
    rc, out, _ = ssh_run(
        f"find {workspace}/outputs -maxdepth 3 -name '*.ply' -printf '%h\\n' 2>/dev/null "
        f"| awk -F'/outputs/' '{{print $2}}' | awk -F'/' '{{print $1}}' | sort -u",
        timeout=10,
    )
    if rc != 0 or not out.strip():
        return []
    return [n.strip() for n in out.strip().splitlines() if n.strip()]


def _scan_ply_files(dataset_override: str = None):
    """Dynamically scan RunPod for all available PLY files.
    If dataset_override is given, scan that dataset's output dir instead of
    the one configured in Pod Config."""
    if dataset_override:
        out_dir = _rpath(f"outputs/{dataset_override}")
    else:
        out_dir = _output_dir()
    # Single SSH call — find all .ply files under the output directory
    rc, out, _ = ssh_run(
        f"find {out_dir} -maxdepth 2 -name '*.ply' -printf '%T@ %p\\n' 2>/dev/null | sort -rn",
        timeout=10,
    )
    # Resolve canonical model PLY path for this dataset (honours override)
    model_ply = f"{out_dir}/model/point_cloud/iteration_30000/point_cloud.ply"

    if rc != 0 or not out.strip():
        return {"Trained (raw)": model_ply}

    # Also include the raw training PLY
    rc2, _, _ = ssh_run(f"test -f {model_ply} && echo y", timeout=5)

    options = {}
    # Friendly names for known files
    _friendly = {
        "tree01_labelled_coloured.ply": "Labelled coloured",
        "tree01_labelled.ply": "Labelled",
        "filtered_point_cloud.ply": "Filtered (bbox)",
        "point_cloud.ply": "Trained (raw)",
        "input.ply": "Input (SfM)",
    }
    seen_names = set()
    for line in out.strip().splitlines():
        parts = line.strip().split(" ", 1)
        if len(parts) != 2:
            continue
        path = parts[1]
        fname = Path(path).name
        label = _friendly.get(fname, fname)
        # Disambiguate duplicates from subdirs
        if label in seen_names:
            subdir = Path(path).parent.name
            label = f"{label} ({subdir})"
        seen_names.add(label)
        options[label] = path

    # Always include raw training PLY if it exists and wasn't found by find
    if rc2 == 0 and model_ply not in options.values():
        options["Trained (raw)"] = model_ply

    return options if options else {"Trained (raw)": model_ply}


def render_viewer():
    page_header("eye", "3D Viewer", "Visualize your 3D Gaussian Splatting result")

    if not deps_met("viewer"):
        st.warning(f"Complete first: {', '.join(missing_deps('viewer'))}")
        return

    VIEWER_PORT = 8082

    col_main, col_side = st.columns([3, 1])

    with col_main:
        viewer_status = st.session_state["steps"]["viewer"]["status"]

        if viewer_status == "done":
            # Append a cache-buster keyed to the launched PLY+timestamp so the
            # iframe is a NEW DOM element every time something changes — forces
            # the browser to reload viser instead of showing a stale frame.
            _launch_token = st.session_state["steps"]["viewer"]["result"].get("launch_token", "")
            _iframe_url = f"http://localhost:{VIEWER_PORT}"
            if _launch_token:
                _iframe_url += f"?v={_launch_token}"
            try:
                st.components.v1.iframe(_iframe_url, height=500, scrolling=True)
            except Exception:
                st.markdown(f"""
                <div class="stat-card" style="height:400px;display:flex;align-items:center;justify-content:center;flex-direction:column;">
                    <div style="font-size:3rem;margin-bottom:1rem;">🌲</div>
                    <div style="color:var(--text-muted);">Open viewer in browser</div>
                    <a href="http://localhost:{VIEWER_PORT}" target="_blank" style="color:var(--primary);margin-top:0.5rem;">http://localhost:{VIEWER_PORT}</a>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="stat-card" style="height:400px;display:flex;align-items:center;justify-content:center;flex-direction:column;">
                <div style="font-size:3rem;margin-bottom:1rem;">🌲</div>
                <div style="color:var(--text-muted);">Select a model and launch viewer</div>
            </div>
            """, unsafe_allow_html=True)

    with col_side:
        st.markdown("#### Dataset")
        # Discover all trained datasets on the pod and let user switch between
        # them without going back to Pod Config.
        datasets = _list_trained_datasets()
        current = st.session_state["config"]["dataset_name"]
        if datasets:
            # Put current at the top of the list so it stays default
            ordered = [current] + [d for d in datasets if d != current]
            ordered = [d for d in ordered if d in datasets or d == current]
            sel_dataset = st.selectbox(
                "Dataset", ordered, index=0, label_visibility="collapsed",
                help="Switch between trained datasets without changing the active Pod Config dataset.",
                key="viewer_dataset_select",
            )
        else:
            sel_dataset = current
            st.caption("No trained datasets found.")

        st.markdown("#### Model")
        # Dynamically scan for PLY files in the SELECTED dataset's output dir
        ply_options = _scan_ply_files(dataset_override=sel_dataset)
        ply_choice = st.selectbox("PLY file", list(ply_options.keys()), index=0,
                                  label_visibility="collapsed",
                                  key=f"viewer_ply_select_{sel_dataset}")
        target_ply = ply_options[ply_choice]
        st.caption(f"`{Path(target_ply).name}`  ·  dataset: `{sel_dataset}`")

        # Track which PLY is currently loaded
        loaded_ply = st.session_state["steps"]["viewer"]["result"].get("ply", "")

        # Helper that does the kill + relaunch + token bump in one call.
        # Used by both the Launch button and the dropdown-change detector.
        def _do_launch_viewer(ply_to_load):
            ssh_run(
                f"cat > /tmp/launch_viewer.sh << 'SCRIPT'\n"
                f"#!/bin/bash\n"
                f"pgrep -f 'view_gaussians.py' | xargs -r kill -9 2>/dev/null\n"
                f"sleep 1\n"
                f"rm -f /workspace/viser.log\n"
                f"nohup python3 -u {_rpath('forest_3dgs/scripts/view_gaussians.py')} "
                f"--ply {ply_to_load} --port {VIEWER_PORT} "
                f"> /workspace/viser.log 2>&1 &\n"
                f"disown\n"
                f"SCRIPT\n"
                f"chmod +x /tmp/launch_viewer.sh",
                timeout=5,
            )
            ssh_run("bash /tmp/launch_viewer.sh", timeout=15)
            # Wait for viser to actually bind before declaring done
            ssh_run('until grep -q "Viewer running" /workspace/viser.log 2>/dev/null; '
                    'do sleep 1; done', timeout=30)
            st.session_state["steps"]["viewer"]["status"] = "done"
            st.session_state["steps"]["viewer"]["result"] = {
                "port": VIEWER_PORT,
                "ply": ply_to_load,
                "launch_token": str(int(time.time())),  # cache-buster for iframe
            }
            _save_state()

        # Auto-relaunch: if the user picked a different PLY in the dropdown
        # than what's currently loaded, relaunch automatically without
        # requiring another button press.
        if (viewer_status == "done"
                and loaded_ply
                and target_ply != loaded_ply):
            with st.spinner(f"Switching to {Path(target_ply).name}..."):
                _do_launch_viewer(target_ply)
            st.rerun()

        if st.button("▶ Launch Viewer", type="primary", use_container_width=True):
            with st.spinner("Launching viser..."):
                _do_launch_viewer(target_ply)
            st.rerun()

        if viewer_status == "done" and loaded_ply:
            loaded_name = Path(loaded_ply).name
            loaded_dataset = Path(loaded_ply).parts[-2] if len(Path(loaded_ply).parts) > 2 else "?"
            badge(f"Viewing: {loaded_dataset} / {loaded_name}", "green")

        if st.button("Stop Viewer", use_container_width=True):
            # Use kill + pgrep to avoid pkill matching the SSH session
            ssh_run("kill $(pgrep -f 'view_gaussians[.]py') 2>/dev/null; true", timeout=5)
            st.session_state["steps"]["viewer"]["status"] = "not_started"
            st.session_state["steps"]["viewer"]["result"] = {}
            _save_state()
            st.rerun()

        # ── Reset Viewer ─────────────────────────────────────────────
        # Common failure mode: pod-side viser died (OOM, crash, manual kill)
        # OR the local SSH tunnel went stale (laptop sleep, network blip).
        # The iframe then shows "localhost refused to connect" until BOTH
        # are restarted. This button does exactly what we do manually:
        #   1. kill any existing pod-side viser
        #   2. relaunch it pointing at the current target_ply
        #   3. wait for "Viewer running" in its log
        #   4. kill any local ssh -L 8082 forward
        #   5. re-establish the tunnel
        #   6. verify HTTP 200
        if st.button("↻ Reset Viewer (kill+restart+retunnel)",
                     use_container_width=True,
                     help="Use when the iframe shows 'localhost refused to connect'. "
                          "Kills pod-side viser, restarts it, force-resets the local "
                          "SSH tunnel — same sequence we run manually."):
            import subprocess
            with st.spinner("Resetting viser + tunnel..."):
                alias = st.session_state["config"]["ssh_alias"]
                # 1+2: kill + launch on pod (use a script so pkill doesn't kill our ssh)
                ssh_run(
                    f"cat > /tmp/reset_viewer.sh << 'SCRIPT'\n"
                    f"#!/bin/bash\n"
                    f"pgrep -f 'view_gaussians.py' | xargs -r kill -9 2>/dev/null\n"
                    f"sleep 1\n"
                    f"rm -f /workspace/viser.log\n"
                    f"nohup python3 -u {_rpath('forest_3dgs/scripts/view_gaussians.py')} "
                    f"--ply {target_ply} --port {VIEWER_PORT} "
                    f"> /workspace/viser.log 2>&1 &\n"
                    f"disown\n"
                    f"SCRIPT\n"
                    f"chmod +x /tmp/reset_viewer.sh",
                    timeout=5,
                )
                ssh_run("bash /tmp/reset_viewer.sh", timeout=15)

                # 3: wait until viser logs that it's serving
                ssh_run(
                    'until grep -q "Viewer running" /workspace/viser.log 2>/dev/null; '
                    'do sleep 1; done',
                    timeout=30,
                )

                # 4: kill any local ssh forward on 8082 (by PID so we don't kill the wrong ssh)
                try:
                    out = subprocess.check_output(
                        ["lsof", "-iTCP:8082", "-sTCP:LISTEN", "-P", "-t"],
                        text=True, env=_enriched_env(),
                    ).strip().splitlines()
                    for pid in out:
                        if pid.strip().isdigit():
                            subprocess.run(["kill", "-9", pid.strip()],
                                           env=_enriched_env(),
                                           check=False)
                except subprocess.CalledProcessError:
                    pass
                time.sleep(1)

                # 5: re-establish the tunnel as a daemonized -fN process
                try:
                    subprocess.run(
                        ["ssh", "-fN", "-L", f"{VIEWER_PORT}:localhost:{VIEWER_PORT}", alias],
                        env=_enriched_env(),
                        timeout=10,
                        check=False,
                    )
                except subprocess.TimeoutExpired:
                    pass
                time.sleep(2)

                # 6: verify
                try:
                    probe = subprocess.run(
                        ["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}",
                         f"http://localhost:{VIEWER_PORT}/", "--max-time", "5"],
                        capture_output=True, text=True, timeout=10,
                        env=_enriched_env(),
                    )
                    code = probe.stdout.strip()
                except Exception:
                    code = "—"

            st.session_state["steps"]["viewer"]["status"] = "done"
            st.session_state["steps"]["viewer"]["result"] = {
                "port": VIEWER_PORT,
                "ply": target_ply,
                "launch_token": str(int(time.time())),
            }
            _save_state()
            if code == "200":
                st.success(f"✓ Viser + tunnel restored (HTTP {code}). Refresh the iframe above.")
            else:
                st.warning(f"Restart complete but tunnel probe returned HTTP {code}. "
                           f"Refresh the page; if still broken, check pod-side viser.log.")
            st.rerun()

        st.divider()
        st.markdown("#### Info")
        rc, out, _ = ssh_run(f"wc -c {target_ply} 2>/dev/null | awk '{{print $1}}'")
        if rc == 0 and out.strip().isdigit():
            size_mb = int(out.strip()) / (1024*1024)
            st.markdown(f"Size: **{size_mb:.1f} MB**")

        st.divider()
        st.markdown("#### Download")
        local_ply_dir = str(PROJECT_ROOT / "downloads")
        if st.button("Download PLY", use_container_width=True,
                      help="Download to local machine for SuperSplat"):
            Path(local_ply_dir).mkdir(exist_ok=True)
            local_path = f"{local_ply_dir}/{Path(target_ply).name}"
            with st.spinner("Downloading..."):
                rc = subprocess.run(
                    ["scp", f"{st.session_state['config']['ssh_alias']}:{target_ply}", local_path],
                    capture_output=True, timeout=120,
                ).returncode
            if rc == 0:
                st.success(f"Saved: `{local_path}`")
            else:
                st.error("Download failed")

        st.divider()
        st.markdown("#### Links")
        st.markdown(f"[Open Viewer](http://localhost:{VIEWER_PORT})")
        st.markdown("[SuperSplat](https://supersplat.io) — drag & drop PLY")


# ═══════════════════════════════════════════════════════════════════════════════
# Router
# ═══════════════════════════════════════════════════════════════════════════════

RENDERERS = {
    "pod_config":  render_pod_config,
    "data_prep":   render_data_prep,
    "upload":      render_upload,
    "pod_setup":   render_pod_setup,
    "colmap":      render_colmap,
    "undistort":   render_undistort,
    "train":       render_train,
    "filter":      render_filter,
    "label_lift":  render_label_lift,
    "viewer":      render_viewer,
}


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    init_state()
    render_sidebar()

    # Header bar
    st.markdown("""
    <div style="display:flex;align-items:center;justify-content:space-between;
                padding:0.5rem 0;margin-bottom:0.5rem;border-bottom:1px solid var(--border);">
        <span style="font-size:0.85rem;color:var(--text-muted);">Eucalyptus Tree Reconstruction Pipeline</span>
    </div>
    """, unsafe_allow_html=True)

    active = st.session_state["active_step"]
    renderer = RENDERERS.get(active, render_pod_config)
    renderer()


if __name__ == "__main__":
    main()
