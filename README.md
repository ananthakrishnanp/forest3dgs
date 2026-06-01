# Forest 3DGS — Vision-Only Semantic Label Lifting for Synthetic Forest Reconstruction

A vision-only pipeline that reconstructs synthetic *Eucalyptus* scenes with **3D Gaussian Splatting** and lifts 2D semantic masks onto the Gaussians by **depth-buffered multi-view voting** — producing a per-Gaussian labelled point cloud (trunk / foliage / background) with **no manual 3D annotation**. Driven end-to-end from a Streamlit dashboard.

## Pipeline

| Stage | Script |
|---|---|
| 1. Render synthetic *Eucalyptus* in Unreal Engine 5 (path-traced RGB + greyscale class masks) | `scripts/render_scene.py`, `render_scene_mrq.py` |
| 2. Recover cameras with COLMAP | `scripts/run_colmap.sh` |
| 3. Prepare data (undistort, mask alignment) | `scripts/prepare_ue_data.py`, `undistort_masks.py`, `generate_masks_tree.py` |
| 4. Train an Inria 3D Gaussian Splatting model | (gaussian-splatting, installed by `setup_runpod.sh`) |
| 5. Density-aware filter (bbox + connected-component) | `scripts/filter_gaussians.py` |
| 6. Lift labels by multi-view voting + weak-foreground guard + class-aware k-NN | `scripts/lift_tree01.py` |
| 7. Export a labelled PLY and view it | `scripts/view_gaussians.py`, `ply2splat.py` |

## Repository layout
```
dashboard/    Streamlit pipeline control UI (drives the whole workflow)
scripts/      pipeline scripts (render → COLMAP → prepare → filter → lift → view)
bin/          CLI helpers (pod shell/sync, dashboard, viewer tunnel)
```

## Setup

### Local
```bash
pip install -r requirements.txt
```
You also need the Inria **gaussian-splatting** renderer (`diff-gaussian-rasterization`, `simple-knn`) and **COLMAP**. `setup_runpod.sh` installs both on a fresh GPU box.

### RunPod + dashboard (recommended)
Training 3DGS needs a CUDA GPU; run it on a [RunPod](https://runpod.io) instance and drive it from the dashboard.

1. Spin up a RunPod GPU instance (CUDA 12.x).
2. Add an SSH alias named `runpod` to `~/.ssh/config` (used by the scripts and `bin/` helpers):
   ```
   Host runpod
       HostName <your-pod-ip>
       Port <your-pod-port>
       User root
       IdentityFile ~/.ssh/id_ed25519
   ```
3. Launch the dashboard locally:
   ```bash
   streamlit run dashboard/app.py
   ```
4. On the **Pod Setup** page, set the **Repo Clone URL** to your fork, then click **Git Pull / Clone** and **Setup** — this installs COLMAP, gaussian-splatting, and dependencies on the pod.
5. Step through the pipeline from the dashboard: **render → COLMAP → undistort → train → filter → lift → view**. Logs and results stream back live; the labelled cloud is viewable in the viser viewer over an SSH tunnel.

CLI alternative (on the pod): `bash scripts/run_tree01_runpod.sh <dataset_name>`. Sync code/data with `sync_to_runpod.sh` and pull results with `sync_from_runpod.sh`.

> Set the dashboard **Repo Clone URL** and the `POD_SSH_ALIAS` env var (default `runpod`) to your own values. No credentials are stored in the repo; the dashboard takes a GitHub PAT and any S3 keys at runtime.

## Data
Synthetic *Eucalyptus* scenes (UE5/SpeedTree assets, rendered images, point clouds — multiple GB) are **not** included. The pipeline expects, per scene, a COLMAP dataset (`sparse/0/`) plus paired greyscale class masks (sky 0, ground ≈204, wood ≈235, foliage 255 under the tonemapped render).

## License
MIT — see [LICENSE](LICENSE).

Built on [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) (Kerbl et al., 2023) and [COLMAP](https://colmap.github.io/).
