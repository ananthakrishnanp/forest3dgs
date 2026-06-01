────────────────────────────────────────────────────────────────────────
  forest_3dgs / bin — terminal entry points
────────────────────────────────────────────────────────────────────────

  Add this directory to PATH once and call the scripts by name:
      export PATH="$PWD/bin:$PATH"      # current shell only
      # or add to ~/.zshrc:
      echo 'export PATH="'$PWD'/bin:$PATH"' >> ~/.zshrc

  Otherwise run them as `bin/<script>`.


  AVAILABLE COMMANDS
  ──────────────────

  dashboard               start the Streamlit dashboard on :8501 (COLMAP)
  dashboard ue            start the UE-poses variant (app_ue.py)
  dashboard --port 8502   custom port

  dashboard-stop          kill running dashboards
  dashboard-logs          tail the live streamlit log

  pod                     interactive SSH shell on the RunPod pod
  pod status              GPU / disk / running processes summary
  pod logs colmap         tail /workspace/colmap.log (or: train, lift, viser, setup)
  pod -- nvidia-smi       one-shot command

  pod-sync                push scripts/ + dashboard/ + requirements.txt to pod
  pod-sync --all          push entire repo (minus data/output/.git)
  pod-sync --pull         pull /workspace/outputs/ back into ./outputs/

  viewer                  SSH-tunnel localhost:8082 -> pod:8082 (viser viewer)
  viewer --port 9000      override local port

  clean-pod               wipe current dataset's pod artifacts + reset state
  clean-pod --keep-images keep RGBs/masks (skip re-upload), drop COLMAP/output
  clean-pod --dry-run     show what would be deleted, don't run

  colmap-watch            poll COLMAP mapper progress (etime / CPU / sparse files)
                          until sparse/0/cameras.txt is written
  colmap-watch --interval 30


  ENVIRONMENT
  ───────────

  POD_SSH_ALIAS    SSH alias for the pod (default: "runpod")
                   Set in ~/.zshrc if you use a different name:
                       export POD_SSH_ALIAS=mypod

  All scripts are POSIX bash, no external dependencies beyond:
      ssh, rsync, lsof, streamlit, python3
