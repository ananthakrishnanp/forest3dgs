"""
populate_sequence.py
====================
Populates an existing UE5 Level Sequence with 300 orbital camera keyframes
based on the eucalyptus tree's actual world-space bounds.

Run ONCE via:  Tools > Execute Python Script

What it does:
  1. Reads SPT_EUCAM_MAT_V001 bounding box → computes FOCUS_Z and distances
  2. Builds the same 300-shot orbital grid as render_scene.py
  3. Writes CONSTANT keyframes onto GsplatRenderCam's transform track
     (one keyframe per frame, no interpolation between poses)
  4. Ensures a single Camera Cut section covers the full 300-frame range
  5. Saves the Level Sequence asset

After running:
  - In Movie Render Queue: render to D:/GSplat/eucalyptus_eucam_v001/images/
    Frame 0000 = shot 0, frame 0299 = shot 299
  - For the mask pass, run mrq_mask_pass.py

MRQ SETTINGS THAT MATTER FOR THIS WORKFLOW:
  Anti-aliasing -> Spatial Sample Count: 32 (good for deferred/quality)
  Anti-aliasing -> Render Warm Up Count: 64 (path tracer convergence per frame)
  Output -> File Name Format: {frame_number}   <-- set this manually in MRQ UI
  Output -> Zero Pad Frame Numbers: 4
  Output -> Output Resolution: 4096x4096
"""

import unreal
import math

# =============================================================================
# CONFIG — must match render_scene.py
# =============================================================================

# Content Browser path to your Level Sequence (no file extension)
SEQUENCE_PATH   = "/Game/ThirdPerson/NewLevelSequence"

# Tree actor selection — list of substring patterns (case-insensitive). All
# actors whose label/name contains ANY of these patterns are picked up. Their
# bounds are unioned to compute the orbital centre + distances.
#   single tree : TREE_ACTOR_PATTERNS = ["SPT_EUCAM_MAT_V001"]
#   cluster     : TREE_ACTOR_PATTERNS = ["SM_EUCAM_YNG"]   (matches YNG, YNG2, YNG3)
#   mixed names : TREE_ACTOR_PATTERNS = ["SM_EUCAM", "SM_EUFAS"]
TREE_ACTOR_PATTERNS = ["SM_EUCAM_YNG"]
# Legacy single-tree name — only used if TREE_ACTOR_PATTERNS finds nothing.
TREE_ACTOR_NAME = "SPT_EUCAM_MAT_V001"
# Fallback orbital centre (UE cm) — used only if no actor found.
TREE_X          = 22350.0
TREE_Y          = 9940.0
TREE_Z          =   0.0

# Shot grid
NUM_YAW_STEPS = 20
PITCH_ANGLES  = [-5, 5, 20, 40, 65]    # degrees above horizon

# Fallback if tree bounds cannot be read
FOCUS_Z_FALLBACK   =  800.0
DISTANCES_FALLBACK = [2500, 3500, 4500]

# Display rate for the Level Sequence
# 30 fps is a natural choice: frame 0000 = shot 0, frame 0299 = shot 299.
# MRQ renders every frame as a PNG so 300 frames = 300 output images.
DISPLAY_FPS = unreal.FrameRate(30, 1)


# =============================================================================
# SHARED HELPERS (mirror of render_scene.py)
# =============================================================================

def get_all_actors():
    return unreal.get_editor_subsystem(
        unreal.EditorActorSubsystem).get_all_level_actors()


def get_actor_by_name(name):
    for a in get_all_actors():
        if a.get_actor_label() == name or a.get_name() == name:
            return a
    return None


def find_tree_actors():
    """Return a list of all actors matching any TREE_ACTOR_PATTERNS substring."""
    actors = get_all_actors()
    matches = []
    for a in actors:
        lbl = a.get_actor_label().lower()
        nm  = a.get_name().lower()
        for p in TREE_ACTOR_PATTERNS:
            if p.lower() in lbl or p.lower() in nm:
                matches.append(a)
                break
    return matches


def compute_camera_params_multi(tree_actors):
    """
    Derive FOCUS_Z, CAMERA_DISTANCES, and the orbital CENTRE (X, Y) from
    the UNION bounds of all tree actors. Distances scale with the cluster's
    longest horizontal extent so the orbit captures every tree.
    """
    # Union AABB across all actors
    xs_min = ys_min = zs_min = float("inf")
    xs_max = ys_max = zs_max = float("-inf")
    labels = []
    for a in tree_actors:
        o, e = a.get_actor_bounds(False)
        xs_min = min(xs_min, o.x - e.x);  xs_max = max(xs_max, o.x + e.x)
        ys_min = min(ys_min, o.y - e.y);  ys_max = max(ys_max, o.y + e.y)
        zs_min = min(zs_min, o.z - e.z);  zs_max = max(zs_max, o.z + e.z)
        labels.append(a.get_actor_label())

    centre_x = (xs_min + xs_max) * 0.5
    centre_y = (ys_min + ys_max) * 0.5
    centre_z = (zs_min + zs_max) * 0.5

    # Cluster dimensions
    cluster_w  = max(xs_max - xs_min, ys_max - ys_min)        # horizontal span
    cluster_h  = zs_max - zs_min                              # vertical span
    cluster_r  = 0.5 * (cluster_w ** 2 + (ys_max - ys_min) ** 2) ** 0.5
    cluster_r  = max(cluster_w, ys_max - ys_min) * 0.5
    base_z     = zs_min
    focus_z    = base_z + cluster_h * 0.35

    # Distances: scale with cluster radius so we always frame the whole group.
    # Tree-height scale (1.8/2.8/4.2×) is a good starting point, with a floor
    # of 3× cluster_radius so close-orbit isn't intersecting the foliage.
    min_floor = cluster_r * 3.0
    raw       = [cluster_h * 1.8, cluster_h * 2.8, cluster_h * 4.2]
    raw       = [max(d, cluster_w * 1.5) for d in raw]   # also at least 1.5× horizontal span
    distances = [int(round(max(d, min_floor) / 50.0) * 50) for d in raw]

    unreal.log("-- Tree cluster bounds --")
    unreal.log(f"  Actors  ({len(tree_actors)}): {', '.join(labels)}")
    unreal.log(f"  AABB X  : [{xs_min:.0f}, {xs_max:.0f}]")
    unreal.log(f"  AABB Y  : [{ys_min:.0f}, {ys_max:.0f}]")
    unreal.log(f"  AABB Z  : [{zs_min:.0f}, {zs_max:.0f}]")
    unreal.log(f"  Centre  : ({centre_x:.0f}, {centre_y:.0f}) cm")
    unreal.log(f"  Height  : {cluster_h:.0f} cm  ({cluster_h/100:.1f} m)")
    unreal.log(f"  Hwidth  : {cluster_w:.0f} cm  ({cluster_w/100:.1f} m)")
    unreal.log(f"  Focus Z : {focus_z:.0f} cm")
    unreal.log(f"  Dists   : {distances} cm")
    return float(centre_x), float(centre_y), float(focus_z), distances


def compute_camera_params(tree_actor):
    """Single-actor convenience wrapper that returns the same 4-tuple."""
    return compute_camera_params_multi([tree_actor])


def build_shot_list(centre_x, centre_y, focus_z, distances, z_floor):
    """Build a 300-shot orbital around (centre_x, centre_y, focus_z).
    z_floor is the minimum camera-Z (so we don't dip below ground)."""
    shots    = []
    focus    = unreal.Vector(centre_x, centre_y, focus_z)
    yaw_step = 360.0 / NUM_YAW_STEPS

    for dist in distances:
        for pitch_deg in PITCH_ANGLES:
            pitch_rad = math.radians(pitch_deg)
            cos_p     = math.cos(pitch_rad)
            sin_p     = math.sin(pitch_rad)
            for i in range(NUM_YAW_STEPS):
                yaw_deg = i * yaw_step
                yaw_rad = math.radians(yaw_deg)
                cam_x   = centre_x + dist * cos_p * math.cos(yaw_rad)
                cam_y   = centre_y + dist * cos_p * math.sin(yaw_rad)
                cam_z   = focus_z + dist * sin_p
                cam_z   = max(cam_z, z_floor + 50.0)
                cam_loc = unreal.Vector(cam_x, cam_y, cam_z)
                look_rot = unreal.MathLibrary.find_look_at_rotation(cam_loc, focus)
                shots.append({"loc": cam_loc, "rot": look_rot,
                               "dist": dist, "yaw": yaw_deg, "pitch": pitch_deg})
    return shots


# =============================================================================
# SEQUENCE UTILITIES
# =============================================================================

def get_or_spawn_camera():
    """Return the GsplatRenderCam actor, spawning it if absent."""
    cam = get_actor_by_name("GsplatRenderCam")
    if not cam:
        subsystem = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
        cam = subsystem.spawn_actor_from_class(
            unreal.CineCameraActor, unreal.Vector(TREE_X, TREE_Y, 500))
        cam.set_actor_label("GsplatRenderCam")
        unreal.log("Spawned new GsplatRenderCam")

    # Always apply settings (covers existing + freshly spawned cameras)
    cine = cam.get_cine_camera_component()
    if cine:
        cine.set_editor_property("current_aperture", 22.0)
        fs = cine.get_editor_property("focus_settings")
        fs.focus_method = unreal.CameraFocusMethod.DISABLE
        cine.set_editor_property("focus_settings", fs)

        # Disable motion blur via post-process override on the camera
        try:
            pp = cine.get_editor_property("post_process_settings")
            pp.override_motion_blur_amount = True
            pp.motion_blur_amount = 0.0
            pp.override_motion_blur_max = True
            pp.motion_blur_max = 0.0
            cine.set_editor_property("post_process_settings", pp)
            unreal.log("  Camera: DOF disabled, f/22, motion blur OFF")
        except Exception as e:
            unreal.log_warning(f"  Could not set motion blur override: {e}")
            unreal.log("  Camera: DOF disabled, f/22")

    return cam


def find_or_add_binding(seq, camera_actor):
    """Return the camera binding in the sequence, adding it if missing."""
    label = camera_actor.get_actor_label()
    for b in seq.get_bindings():
        if label in str(b.get_display_name()):
            unreal.log(f"  Found existing binding: {b.get_display_name()}")
            return b
    b = seq.add_possessable(camera_actor)
    unreal.log(f"  Added new camera binding: {b.get_display_name()}")
    return b


def clear_and_add_transform_section(cam_binding, num_frames):
    """
    Find (or add) a MovieScene3DTransformTrack on the camera binding,
    clear all existing sections, and return a fresh section covering
    frames 0 .. num_frames.
    """
    transform_track = None
    for track in cam_binding.get_tracks():
        if track.get_class().get_name() == "MovieScene3DTransformTrack":
            transform_track = track
            break
    if transform_track is None:
        transform_track = cam_binding.add_track(unreal.MovieScene3DTransformTrack)
        unreal.log("  Added MovieScene3DTransformTrack")
    else:
        for s in transform_track.get_sections():
            transform_track.remove_section(s)
        unreal.log("  Cleared existing transform sections")

    section = transform_track.add_section()

    # Set section range in display-rate frames
    # Using set_start/end_frame which is available across UE5.x
    section.set_start_frame_bounded(True)
    section.set_end_frame_bounded(True)
    section.set_start_frame(0)
    section.set_end_frame(num_frames)

    return section


def _add_key_compat(channel, frame_number, value):
    """
    Add a CONSTANT keyframe to a channel, handling UE 5.4.4 API variations.
    Tries multiple signatures until one works.
    """
    # Resolve the CONSTANT interpolation enum — name varies across UE versions
    const_interp = None
    for enum_path in (
        "unreal.SequencerInterpolation.CONSTANT",
        "unreal.ERichCurveInterpMode.RCIM_CONSTANT",
        "unreal.RichCurveInterpMode.RCIM_CONSTANT",
    ):
        try:
            const_interp = eval(enum_path)
            break
        except (AttributeError, NameError):
            pass

    # Try 1: full kwargs (UE 5.3+)
    if const_interp is not None:
        try:
            channel.add_key(
                frame_number, value,
                sub_frame=0.0,
                time_unit=unreal.MovieSceneTimeUnit.DISPLAY_RATE,
                new_interp_mode=const_interp,
            )
            return
        except (TypeError, AttributeError):
            pass

    # Try 2: positional args
    if const_interp is not None:
        try:
            channel.add_key(
                frame_number, value, 0.0,
                unreal.MovieSceneTimeUnit.DISPLAY_RATE,
                const_interp,
            )
            return
        except (TypeError, AttributeError):
            pass

    # Try 3: just frame + value (interpolation defaults to linear — we fix after)
    try:
        channel.add_key(frame_number, value)
        return
    except (TypeError, AttributeError):
        pass

    # Try 4: some 5.4 builds use set_key_value pattern
    try:
        key = channel.add_key(frame_number)
        key.set_value(value)
        return
    except (TypeError, AttributeError):
        pass

    unreal.log_warning(
        f"  add_key failed on {type(channel).__name__}. "
        f"Available methods: {[m for m in dir(channel) if not m.startswith('_') and 'key' in m.lower()]}")


def write_keyframes(section, shots):
    """
    Write one CONSTANT keyframe per shot to the transform section channels.

    Channel order for MovieScene3DTransformSection (all UE5 versions):
      0 = Translation X
      1 = Translation Y
      2 = Translation Z
      3 = Rotation X  (maps to Rotator.Pitch in UE's FMovieScene3DTransformSection)
      4 = Rotation Y  (maps to Rotator.Yaw)
      5 = Rotation Z  (maps to Rotator.Roll)
      6 = Scale X  (we leave these alone — section defaults to 1,1,1)
      7 = Scale Y
      8 = Scale Z

    NOTE: UE5.4 changed the channel enum ordering for scale; if your scale
    channels are wrong, check in the Sequencer Channels debugger.
    """
    # ── UE 5.4.4 CHANNEL RESOLUTION ──────────────────────────────────────────
    # UE 5.4 uses double-precision transform channels (MovieSceneDoubleChannel)
    # and the Python API surface changed from earlier versions.
    # We probe the section to find the right accessor.

    # Diagnostic: log what's available on this section object
    channel_methods = [m for m in dir(section) if 'channel' in m.lower()]
    unreal.log(f"  Section type: {section.get_class().get_name()}")
    unreal.log(f"  Channel-related methods: {channel_methods}")

    channels = None

    # Attempt 1: get_all_channels()  (UE 5.3+)
    if channels is None and hasattr(section, 'get_all_channels'):
        try:
            channels = section.get_all_channels()
            unreal.log(f"  get_all_channels() -> {len(channels)} channels")
        except Exception as e:
            unreal.log_warning(f"  get_all_channels() failed: {e}")

    # Attempt 2: get_channels()  (UE 5.0–5.2)
    if channels is None and hasattr(section, 'get_channels'):
        try:
            channels = section.get_channels()
            unreal.log(f"  get_channels() -> {len(channels)} channels")
        except Exception as e:
            unreal.log_warning(f"  get_channels() failed: {e}")

    # Attempt 3: find_channels_by_type — double channels (UE 5.4 transforms)
    if (channels is None or len(channels) == 0) and hasattr(section, 'find_channels_by_type'):
        for ch_type_name in ('MovieSceneScriptingDoubleChannel',
                             'MovieSceneScriptingFloatChannel'):
            ch_type = getattr(unreal, ch_type_name, None)
            if ch_type is None:
                continue
            try:
                channels = section.find_channels_by_type(ch_type)
                if channels and len(channels) >= 6:
                    unreal.log(f"  find_channels_by_type({ch_type_name}) -> {len(channels)}")
                    break
            except Exception as e:
                unreal.log_warning(f"  find_channels_by_type({ch_type_name}) failed: {e}")

    if not channels or len(channels) < 6:
        unreal.log_error(
            f"Could not get >=6 transform channels (got {len(channels) if channels else 0}).\n"
            f"Available methods on section: {channel_methods}\n"
            "Please paste this log — it will help debug the API for UE 5.4.4.")
        return

    # Log channel types for debugging
    unreal.log(f"  Channel[0] type: {type(channels[0]).__name__}")

    # ── WRITE KEYFRAMES ───────────────────────────────────────────────────────
    n = len(shots)
    for frame_idx, shot in enumerate(shots):
        frame = unreal.FrameNumber(frame_idx)
        loc   = shot["loc"]
        rot   = shot["rot"]

        # UE transform section channels are ordered:
        #   Tx, Ty, Tz, Rx(ROLL), Ry(PITCH), Rz(YAW), Sx, Sy, Sz
        # FRotator members are (Pitch, Yaw, Roll) — different order!
        values = [loc.x, loc.y, loc.z, rot.roll, rot.pitch, rot.yaw]

        for ch_idx, val in enumerate(values):
            ch = channels[ch_idx]
            _add_key_compat(ch, frame, float(val))

        if frame_idx % 60 == 0:
            unreal.log(f"  Keyframe {frame_idx}/{n}  "
                       f"pos=({loc.x:.0f}, {loc.y:.0f}, {loc.z:.0f})")

    unreal.log(f"  All {n} keyframes written")


def setup_camera_cut_track(seq, cam_binding, num_frames):
    """
    Ensure a single Camera Cut section covers frames 0..num_frames pointing
    at the GsplatRenderCam binding.  Any existing sections are cleared first.
    """
    cut_track = None
    for t in seq.get_tracks():
        if t.get_class().get_name() == "MovieSceneCameraCutTrack":
            cut_track = t
            break
    if cut_track is None:
        cut_track = seq.add_master_track(unreal.MovieSceneCameraCutTrack)
        unreal.log("  Added CameraCutTrack")
    else:
        for s in cut_track.get_sections():
            cut_track.remove_section(s)
        unreal.log("  Cleared existing Camera Cut sections")

    cut_section = cut_track.add_section()
    cut_section.set_start_frame_bounded(True)
    cut_section.set_end_frame_bounded(True)
    cut_section.set_start_frame(0)
    cut_section.set_end_frame(num_frames)

    # Assign the camera binding to this cut
    binding_id = seq.get_binding_id(cam_binding)
    try:
        cut_section.set_camera_binding_id(binding_id)
    except AttributeError:
        # Older API: property assignment
        cut_section.camera_binding_id = binding_id

    unreal.log(f"  Camera Cut: frames 0–{num_frames} -> GsplatRenderCam")


# =============================================================================
# SEQUENCE RESOLVER
# =============================================================================

def resolve_sequence(preferred_path):
    """
    Return (LevelSequence asset, resolved_path) using this priority order:

      1. Try loading the preferred_path directly (works if the asset is exactly there)
      2. Search the Asset Registry for ANY LevelSequence named 'NewLevelSequence'
         anywhere in /Game/ — covers sequences nested in sub-folders
      3. Search for ANY LevelSequence in /Game/ (picks the first result if unique)
      4. Create a new sequence at preferred_path as a last resort

    Logs exactly which path was used so you can update SEQUENCE_PATH to skip
    discovery on future runs.
    """
    # ── 1. Direct load ─────────────────────────────────────────────────────────
    seq = unreal.load_asset(preferred_path)
    if seq:
        unreal.log(f"Sequence loaded directly: {preferred_path}")
        return seq, preferred_path

    unreal.log(f"Direct load failed for '{preferred_path}' — searching Asset Registry...")

    # ── 2. Asset Registry search ───────────────────────────────────────────────
    ar     = unreal.AssetRegistryHelpers.get_asset_registry()
    filter_ = unreal.ARFilter(
        class_names         = ["LevelSequence"],
        package_paths       = ["/Game"],
        recursive_paths     = True,
    )
    assets = ar.get_assets(filter_)

    if not assets:
        unreal.log_warning("No LevelSequence assets found in /Game — will create one.")
    else:
        # Prefer an asset whose object name matches the hint in preferred_path
        hint = preferred_path.rstrip("/").split("/")[-1].lower()
        exact_match = [a for a in assets
                       if str(a.asset_name).lower() == hint]
        candidates  = exact_match if exact_match else assets

        if len(candidates) > 1:
            names = [str(a.package_name) for a in candidates]
            unreal.log_warning(
                f"Found {len(candidates)} sequences matching '{hint}': {names}\n"
                f"Using the first: {names[0]}\n"
                f"Update SEQUENCE_PATH to pin a specific one.")

        # object_path removed in UE5.1 -- reconstruct from package_name
        load_path = str(candidates[0].package_name)
        seq = unreal.load_asset(load_path)
        if seq:
            unreal.log(f"Sequence found via Asset Registry: {load_path}")
            unreal.log(f"  -> Update SEQUENCE_PATH = \"{load_path}\" to skip search next run.")
            return seq, load_path

    # ── 3. Create a new sequence at preferred_path ─────────────────────────────
    unreal.log(f"Creating new LevelSequence at '{preferred_path}'...")
    parent_pkg = "/".join(preferred_path.split("/")[:-1]) or "/Game"
    asset_name = preferred_path.split("/")[-1]

    asset_tools = unreal.AssetToolsHelpers.get_asset_tools()
    seq = asset_tools.create_asset(
        asset_name, parent_pkg,
        unreal.LevelSequence,
        unreal.LevelSequenceFactoryNew(),
    )
    if not seq:
        unreal.log_error(
            f"Could not create sequence at '{preferred_path}'.\n"
            "Create one manually in the Content Browser (right-click > "
            "Animation > Level Sequence) then re-run.")
        return None, None

    unreal.log(f"Created new sequence: {preferred_path}")
    return seq, preferred_path


# =============================================================================
# MAIN
# =============================================================================

def main():
    unreal.log("=" * 60)
    unreal.log("POPULATE SEQUENCE  (orbital 300-shot camera rig)")
    unreal.log("=" * 60)

    # 1. Find tree actors (cluster-aware). Compute orbital centre + distances
    #    from the UNION bounds of every matching actor.
    tree_actors = find_tree_actors()
    if not tree_actors:
        # Legacy single-actor fallback
        single = get_actor_by_name(TREE_ACTOR_NAME)
        if single:
            tree_actors = [single]
    if tree_actors:
        centre_x, centre_y, focus_z, distances = compute_camera_params_multi(tree_actors)
        # Min camera Z = lowest tree base, so we never dip below the ground.
        z_floor = min((a.get_actor_bounds(False)[0].z - a.get_actor_bounds(False)[1].z)
                      for a in tree_actors)
    else:
        unreal.log_warning(
            f"No actors matched TREE_ACTOR_PATTERNS={TREE_ACTOR_PATTERNS} "
            f"or TREE_ACTOR_NAME='{TREE_ACTOR_NAME}' — using hardcoded fallback")
        centre_x, centre_y = TREE_X, TREE_Y
        focus_z, distances = FOCUS_Z_FALLBACK, DISTANCES_FALLBACK
        z_floor = TREE_Z

    # 2. Build the 300-shot orbital list
    shots = build_shot_list(centre_x, centre_y, focus_z, distances, z_floor)
    n     = len(shots)
    unreal.log(f"Shot list: {n} poses "
               f"({len(distances)} dist x {len(PITCH_ANGLES)} pitch x "
               f"{NUM_YAW_STEPS} yaw)")

    # 3. Resolve Level Sequence — auto-discover if the hardcoded path fails
    seq, resolved_path = resolve_sequence(SEQUENCE_PATH)
    if not seq:
        return   # resolve_sequence() already logged the error

    # 4. Configure display rate and playback range
    seq.set_display_rate(DISPLAY_FPS)
    seq.set_playback_start(0)
    seq.set_playback_end(n)
    unreal.log(f"Sequence range: 0–{n} frames @ {DISPLAY_FPS.numerator} fps")

    # 5. Camera actor + binding
    camera_actor = get_or_spawn_camera()
    cam_binding  = find_or_add_binding(seq, camera_actor)

    # 6. Transform track + keyframes
    section = clear_and_add_transform_section(cam_binding, n)
    write_keyframes(section, shots)

    # 7. Camera Cut track
    setup_camera_cut_track(seq, cam_binding, n)

    # 8. Save
    unreal.EditorAssetLibrary.save_asset(resolved_path, only_if_is_dirty=False)
    unreal.log("=" * 60)
    unreal.log(f"DONE — {n} frames written to {resolved_path}")
    unreal.log("")
    unreal.log("NEXT STEPS:")
    unreal.log("  RGB pass:")
    unreal.log("    1. Open Movie Render Queue")
    unreal.log("    2. Set Output > Directory to:")
    unreal.log("         D:/GSplat/eucalyptus_eucam_v001/images")
    unreal.log("    3. Set Output > File Name Format to: {frame_number}")
    unreal.log("    4. Set Output > Zero Pad Frame Numbers: 4")
    unreal.log("    5. In Console Variables, add:")
    unreal.log("         r.MotionBlurQuality = 0")
    unreal.log("         r.MotionBlur.Amount = 0")
    unreal.log("    6. Click Render")
    unreal.log("")
    unreal.log("  Mask pass:")
    unreal.log("    Run mrq_mask_pass.py (handles material swap + MRQ)")
    unreal.log("=" * 60)


main()
