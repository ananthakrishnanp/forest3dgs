"""
UE5 Movie Render Queue — driven by existing LevelSequence
============================================================================
Renders RGB + greyscale segmentation mask pairs programmatically using
Movie Render Queue (the modern cinematic render pipeline) instead of the
per-tick screenshot loop in render_scene.py.

Pipeline:
  1. Discover tree / ground / sky actors in the active level
  2. Render Pass 1 (RGB)  — drives your LevelSequence via MRQ, full quality
  3. Swap actor materials to M_Mask_Wood / M_Mask_Foilage / M_Mask_Ground
     and hide sky/fog actors (so atmospheric scattering doesn't bleed into
     the unlit greyscale render)
  4. Render Pass 2 (Mask) — same LevelSequence, Unlit pass, no AA
  5. Restore materials + un-hide sky actors

Mask greyscale values (sRGB after gamma):
    0   = sky/background      (no material — actor hidden)
  155   = ground              (M_Mask_Ground,  linear 0.333)
  212   = trunk/wood          (M_Mask_Wood,    linear 0.667)
  255   = foliage/leaves      (M_Mask_Foliage, linear 1.0)

PREREQUISITES
  - "Movie Render Queue" plugin enabled (Edit → Plugins → Movie Render Queue)
  - LevelSequence asset exists with a Camera Cut track + animated camera
    that produces NUM_FRAMES frames (default 300 at 30 fps = 10 sec)
  - Mask materials exist at MASK_*_PATH (already present in StarterContent
    for this project)

USAGE
  Tools → Execute Python Script → pick this file.
  Or from Python console:
      exec(open('/path/to/render_scene_mrq.py').read())

  Set DRY_RUN = True to print the discovery plan without rendering.

NOTES
  - MRQ is asynchronous. The mask pass is queued via a callback that fires
    when the RGB pass finishes. Once you trigger this script, walk away —
    do not modify the scene until both passes complete (script logs ALL DONE).
  - To kill mid-render: close the MRQ window, or in console:
        queue = unreal.get_editor_subsystem(unreal.MoviePipelineQueueSubsystem).get_queue()
        queue.delete_all_jobs()
"""

import os
import unreal

# ════════════════════════════════════════════════════════════════════════════
# CONFIG — edit these for each new scene
# ════════════════════════════════════════════════════════════════════════════

# Drag the LevelSequence from Content Browser → use "Copy Reference" → paste here
LEVEL_SEQUENCE_PATH = "/Game/ThirdPerson/NewLevelSequence.NewLevelSequence"


# Drag the level/map asset from Content Browser → "Copy Reference"
LEVEL_MAP_PATH = "/Game/ForestEnvironments/3dgs_3.3dgs_3"

# Output root. images/ and masks/ subdirs are created beneath it.
OUTPUT_DIR = "./data/synthetic/eucalyptus_05"

# Render dimensions — must match the CineCamera's filmback aspect, else MRQ
# letterboxes with black bars. Default 16:9 (4096×2304) matches the stock
# CineCamera 35mm sensor; previous renders used this size successfully.
RENDER_WIDTH  = 4096
RENDER_HEIGHT = 2304

# Spatial supersampling for RGB pass (8 = cinematic quality, 1 = quick)
RGB_SPATIAL_SAMPLES = 8

# Mask material paths (must exist in /Game)
MASK_GROUND_PATH  = "/Game/StarterContent/Materials/M_Mask_Ground.M_Mask_Ground"
MASK_WOOD_PATH    = "/Game/StarterContent/Materials/M_Mask_Wood.M_Mask_Wood"
MASK_FOLIAGE_PATH = "/Game/StarterContent/Materials/M_Mask_Foilage.M_Mask_Foilage"


# Actor discovery (substring match on actor label or internal name, case-insensitive)
TREE_ACTOR_NAME_PATTERNS = ["SM_Tree", "SM_EUFAS", "SM_Eucalyptus", "_EUCAM_"]
GROUND_ACTOR_NAMES       = ["Landscape", "SM_Ground", "SM_Floor", "SM_Plane"]

# For reset_scene(): path to the landscape's "real" material so we can
# restore it after a mask pass. Leave empty to clear (set to None).
# Look in Content Browser — for the RuralAustralia kit it's M_Ground_01.
RESET_LANDSCAPE_MATERIAL_PATH = "/Game/RuralAustralia/Landscape/Materials/M_Ground_01.M_Ground_01"

# Hidden during mask pass only (atmosphere contaminates unlit greyscale)
HIDE_DURING_MASK = [
    "ExponentialHeightFog",
    "VolumetricCloud",
    "SkyAtmosphere",
    "SkyLight",
    "SM_SkySphere",
    "DirectionalLight",
]

# Material-name keywords that indicate a foliage slot (else slot is treated
# as wood). Case-insensitive substring match on the original material's name.
FOLIAGE_NAME_KEYWORDS = [
    "leaf", "leaves", "foliage", "frond", "canopy", "branch_card", "billboard",
]

# When True, print discovery plan only — no rendering
DRY_RUN = False


# ════════════════════════════════════════════════════════════════════════════
# Helpers
# ════════════════════════════════════════════════════════════════════════════

def log(msg):
    unreal.log(f"[mrq] {msg}")


def warn(msg):
    unreal.log_warning(f"[mrq] {msg}")


def err(msg):
    unreal.log_error(f"[mrq] {msg}")


def get_world():
    return unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()


def get_all_actors():
    return unreal.get_editor_subsystem(unreal.EditorActorSubsystem).get_all_level_actors()


def _name_matches(actor, patterns):
    label = actor.get_actor_label().lower()
    iname = actor.get_name().lower()
    return any(p.lower() in label or p.lower() in iname for p in patterns)


def find_actors_by_patterns(patterns):
    return [a for a in get_all_actors() if _name_matches(a, patterns)]


def find_actor_exact(name):
    nl = name.lower()
    for a in get_all_actors():
        if a.get_actor_label().lower() == nl or a.get_name().lower() == nl:
            return a
    return None


def load_asset(path):
    asset = unreal.EditorAssetLibrary.load_asset(path)
    if asset is None:
        err(f"failed to load asset: {path}")
    return asset


def classify_slot(material, slot_name=None):
    """Return 'foliage' if either the slot name OR the material name contains
    a foliage keyword, else 'wood'.

    Slot name is the more reliable signal — it's intrinsic to the mesh and
    doesn't change when we swap materials. The material name is only used as
    a fallback in case the mesh asset uses generic slot names like 'Mat 0'.
    """
    keywords = FOLIAGE_NAME_KEYWORDS
    if slot_name:
        sn = slot_name.lower()
        if any(k in sn for k in keywords):
            return "foliage"
        # If slot name clearly says wood/bark/branch, lock it in
        if any(k in sn for k in ["wood", "bark", "trunk", "stem"]):
            return "wood"
    if material is None:
        return "wood"
    name = material.get_name().lower()
    return "foliage" if any(k in name for k in keywords) else "wood"


def get_static_mesh_component(actor):
    """Return the StaticMeshComponent on an actor if it has one."""
    comps = actor.get_components_by_class(unreal.StaticMeshComponent)
    return comps[0] if comps else None


def get_slot_names(smc):
    """Return a list of material-slot names for a StaticMeshComponent
    (uses the underlying StaticMesh asset's static_materials array)."""
    try:
        mesh = smc.get_editor_property("static_mesh")
        if mesh is None:
            return []
        sm_array = mesh.get_editor_property("static_materials")
        return [str(sm.get_editor_property("material_slot_name")) for sm in sm_array]
    except Exception:
        return []


# ════════════════════════════════════════════════════════════════════════════
# Material swap (mask pass)
# ════════════════════════════════════════════════════════════════════════════

_SAVED_MATERIALS = []   # list of ("SMC"|"LANDSCAPE", target, slot_idx, orig_material)
_HIDDEN_ACTORS   = []   # actors that we hid for the mask pass
_PPV_NO_TONEMAP  = None # the temp PostProcessVolume we spawn for the mask pass


def swap_to_mask_materials():
    """Swap all tree / ground materials to mask materials.
    Records original assignments so restore_materials() can undo it."""
    global _SAVED_MATERIALS
    _SAVED_MATERIALS = []

    mat_ground  = load_asset(MASK_GROUND_PATH)
    mat_wood    = load_asset(MASK_WOOD_PATH)
    mat_foliage = load_asset(MASK_FOLIAGE_PATH)
    if not (mat_ground and mat_wood and mat_foliage):
        err("aborting mask pass — one or more mask materials failed to load")
        return False

    # Trees (and any other static-mesh actors we want to label)
    trees = find_actors_by_patterns(TREE_ACTOR_NAME_PATTERNS)
    log(f"swap_to_mask_materials: {len(trees)} tree actor(s)")
    for actor in trees:
        smc = get_static_mesh_component(actor)
        if smc is None:
            warn(f"  {actor.get_actor_label()} has no StaticMeshComponent — skipping")
            continue
        slot_names = get_slot_names(smc)
        n_slots = smc.get_num_materials()
        for slot_idx in range(n_slots):
            orig = smc.get_material(slot_idx)
            # Guard: refuse to re-swap if the current material is already one
            # of our mask materials — otherwise we'd lose the true original
            # and start classifying everything as wood.
            if orig is not None and orig.get_name().lower().startswith("m_mask_"):
                warn(f"  {actor.get_actor_label()} slot {slot_idx} is already a "
                     f"mask material ({orig.get_name()}) — refusing to re-swap. "
                     f"Manually reset this slot first (Details panel → revert arrow).")
                return False
            _SAVED_MATERIALS.append(("SMC", smc, slot_idx, orig))
            sname = slot_names[slot_idx] if slot_idx < len(slot_names) else None
            cls = classify_slot(orig, slot_name=sname)
            new_mat = mat_foliage if cls == "foliage" else mat_wood
            smc.set_material(slot_idx, new_mat)
            log(f"  {actor.get_actor_label():30s}  slot {slot_idx} "
                f"[{sname or '?':25s}]  "
                f"{orig.get_name() if orig else 'None':30s} → {cls}")

    # Ground — find every Landscape/LandscapeProxy/StreamingProxy in the level
    # by class, not by exact name (World Partition auto-names proxies like
    # "LandscapeStreamingProxy_4_4_0" so name matching fails).
    n_landscape = 0
    for actor in get_all_actors():
        if isinstance(actor, unreal.LandscapeProxy):
            try:
                orig = actor.get_editor_property("landscape_material")
            except Exception:
                orig = None
            _SAVED_MATERIALS.append(("LANDSCAPE", actor, None, orig))
            actor.set_editor_property("landscape_material", mat_ground)
            log(f"  Landscape '{actor.get_actor_label()}' "
                f"[{actor.get_class().get_name()}] → M_Mask_Ground")
            n_landscape += 1

    # Static-mesh ground fallback (only used if no Landscape actor was found)
    if n_landscape == 0:
        for name in GROUND_ACTOR_NAMES:
            actor = find_actor_exact(name)
            if actor is None:
                continue
            smc = get_static_mesh_component(actor)
            if smc:
                for slot_idx in range(smc.get_num_materials()):
                    orig = smc.get_material(slot_idx)
                    _SAVED_MATERIALS.append(("SMC", smc, slot_idx, orig))
                    smc.set_material(slot_idx, mat_ground)
                log(f"  Ground SM '{actor.get_actor_label()}' → M_Mask_Ground")

    return True


def restore_materials():
    """Undo swap_to_mask_materials()."""
    global _SAVED_MATERIALS
    for kind, target, slot_idx, orig in _SAVED_MATERIALS:
        try:
            if kind == "SMC":
                target.set_material(slot_idx, orig)
            elif kind == "LANDSCAPE":
                target.set_editor_property("landscape_material", orig)
        except Exception as e:
            warn(f"restore failed for {kind} slot {slot_idx}: {e}")
    log(f"restored {len(_SAVED_MATERIALS)} material assignment(s)")
    _SAVED_MATERIALS = []


def hide_atmosphere_actors(hide=True):
    global _HIDDEN_ACTORS
    if hide:
        _HIDDEN_ACTORS = []
        for name in HIDE_DURING_MASK:
            a = find_actor_exact(name)
            if a is not None:
                _HIDDEN_ACTORS.append(a)
                a.set_actor_hidden_in_game(True)
                a.set_is_temporarily_hidden_in_editor(True)
        log(f"hid {len(_HIDDEN_ACTORS)} atmosphere actor(s)")
    else:
        for a in _HIDDEN_ACTORS:
            try:
                a.set_actor_hidden_in_game(False)
                a.set_is_temporarily_hidden_in_editor(False)
            except Exception:
                pass
        log(f"un-hid {len(_HIDDEN_ACTORS)} atmosphere actor(s)")
        _HIDDEN_ACTORS = []


def spawn_no_tonemap_volume():
    """Spawn an unbound PostProcessVolume that flattens the filmic tone curve
    and pins auto-exposure to 0 so Unlit mask materials pass through linearly.
    Without this UE's tonemapper compresses [0.667, 1.0] linear into the same
    sRGB bin (235) — wood and foliage become indistinguishable in the PNG.

    Returns the spawned actor (also stored in _PPV_NO_TONEMAP).
    """
    global _PPV_NO_TONEMAP
    subsystem = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    volume = subsystem.spawn_actor_from_class(
        unreal.PostProcessVolume, unreal.Vector(0, 0, 0))
    volume.set_actor_label("MaskPass_NoTonemap")
    # Unbound = covers entire scene
    volume.set_editor_property("unbound", True)
    # Priority above anything else
    volume.set_editor_property("priority", 1e6)

    s = volume.get_editor_property("settings")

    # Auto-exposure → fully manual, bias 0
    s.set_editor_property("override_auto_exposure_method", True)
    s.set_editor_property("auto_exposure_method", unreal.AutoExposureMethod.AEM_MANUAL)
    s.set_editor_property("override_auto_exposure_bias", True)
    s.set_editor_property("auto_exposure_bias", 0.0)
    s.set_editor_property("override_auto_exposure_min_brightness", True)
    s.set_editor_property("auto_exposure_min_brightness", 1.0)
    s.set_editor_property("override_auto_exposure_max_brightness", True)
    s.set_editor_property("auto_exposure_max_brightness", 1.0)

    # Flatten the filmic tone curve to identity
    for prop, val in [
        ("film_slope",       1.0),
        ("film_toe",         0.0),
        ("film_shoulder",    0.0),
        ("film_black_clip",  0.0),
        ("film_white_clip",  0.0),
    ]:
        s.set_editor_property(f"override_{prop}", True)
        s.set_editor_property(prop, val)

    # Kill bloom / DOF / motion blur / lens flares / vignette
    for prop, val in [
        ("bloom_intensity",        0.0),
        ("bloom_threshold",       -1.0),   # negative = don't threshold any pixels
        ("depth_of_field_focal_distance", 0.0),
        ("motion_blur_amount",     0.0),
        ("motion_blur_max",        0.0),
        ("lens_flare_intensity",   0.0),
        ("vignette_intensity",     0.0),
        ("scene_fringe_intensity", 0.0),
        ("ambient_occlusion_intensity", 0.0),
        ("indirect_lighting_intensity", 0.0),  # kill Lumen GI bleed
        ("color_saturation",       unreal.Vector4(1.0, 1.0, 1.0, 1.0)),
        ("color_contrast",         unreal.Vector4(1.0, 1.0, 1.0, 1.0)),
        ("color_gamma",            unreal.Vector4(1.0, 1.0, 1.0, 1.0)),
        ("color_gain",             unreal.Vector4(1.0, 1.0, 1.0, 1.0)),
        ("color_offset",           unreal.Vector4(0.0, 0.0, 0.0, 0.0)),
    ]:
        try:
            s.set_editor_property(f"override_{prop}", True)
            s.set_editor_property(prop, val)
        except Exception:
            pass  # some props don't exist on older UE

    # Switch Lumen GI + reflections off — emissive mask materials would
    # otherwise bounce light onto the surrounding sky/ground and produce
    # a glow halo around the foliage.
    for prop, enum_path, enum_value in [
        ("dynamic_global_illumination_method",
         "DynamicGlobalIlluminationMethod", "NONE"),
        ("reflection_method",
         "ReflectionMethod",                "NONE"),
    ]:
        try:
            enum_cls = getattr(unreal, enum_path, None)
            if enum_cls is not None:
                s.set_editor_property(f"override_{prop}", True)
                s.set_editor_property(prop, getattr(enum_cls, enum_value))
        except Exception:
            pass

    volume.set_editor_property("settings", s)
    _PPV_NO_TONEMAP = volume
    log("spawned MaskPass_NoTonemap PostProcessVolume (unbound, priority 1e6)")
    return volume


def destroy_no_tonemap_volume():
    global _PPV_NO_TONEMAP
    if _PPV_NO_TONEMAP is None:
        # also clean up any volume left behind by a previous crash
        for a in get_all_actors():
            if a.get_actor_label() == "MaskPass_NoTonemap":
                try:
                    a.destroy_actor()
                    log("cleaned up stale MaskPass_NoTonemap volume")
                except Exception:
                    pass
        return
    try:
        _PPV_NO_TONEMAP.destroy_actor()
        log("destroyed MaskPass_NoTonemap volume")
    except Exception as e:
        warn(f"could not destroy MaskPass_NoTonemap volume: {e}")
    _PPV_NO_TONEMAP = None


def reset_scene():
    """Undo our mask-pass side-effects ONLY. Never touch materials the user
    set themselves.

    - Removes any MaskPass_NoTonemap PostProcessVolume(s) we spawned
    - Un-hides any actor in HIDE_DURING_MASK (if temporarily hidden)
    - Restores materials from _SAVED_MATERIALS (the originals we recorded
      before the swap). If _SAVED_MATERIALS is empty (e.g. after a module
      reload), DOES NOT TOUCH materials — user-assigned materials are
      preserved.

    Call from the Python console after a crashed mask-pass run. Safe to call
    on a fresh scene (everything is a no-op).
    """
    # 1) Always-safe: PPV cleanup, even after a module reload (find by label).
    n_ppv = 0
    for a in list(get_all_actors()):
        if a.get_actor_label() == "MaskPass_NoTonemap":
            try:
                a.destroy_actor()
                n_ppv += 1
            except Exception:
                pass
    if n_ppv:
        log(f"reset_scene: removed {n_ppv} MaskPass_NoTonemap volume(s)")

    # 2) Always-safe: un-hide any atmosphere actor that's currently hidden
    #    in the editor.
    n_unhidden = 0
    for name in HIDE_DURING_MASK:
        a = find_actor_exact(name)
        if a is None:
            continue
        try:
            if a.is_temporarily_hidden_in_editor() or a.is_hidden_ed():
                a.set_actor_hidden_in_game(False)
                a.set_is_temporarily_hidden_in_editor(False)
                n_unhidden += 1
        except Exception:
            pass
    if n_unhidden:
        log(f"reset_scene: un-hid {n_unhidden} atmosphere actor(s)")

    # 3) Restore from _SAVED_MATERIALS — only if we actually swapped earlier
    #    in THIS python session. If empty (fresh module / after reload), DO
    #    NOT GUESS what the user wants on their actor materials. Leave them.
    if _SAVED_MATERIALS:
        restore_materials()
    else:
        # Check whether the user's scene is in a known-bad state (any slot
        # currently has an M_Mask_* material, but we have no saved record
        # of what was there before). We can't safely recover this — log a
        # warning so the user knows they need to revert manually.
        bad_slots = []
        for actor in find_actors_by_patterns(TREE_ACTOR_NAME_PATTERNS):
            smc = get_static_mesh_component(actor)
            if smc is None:
                continue
            for i in range(smc.get_num_materials()):
                m = smc.get_material(i)
                if m is not None and m.get_name().lower().startswith("m_mask_"):
                    bad_slots.append((actor.get_actor_label(), i, m.get_name()))
        for a in get_all_actors():
            if isinstance(a, unreal.LandscapeProxy):
                try:
                    lm = a.get_editor_property("landscape_material")
                    if lm is not None and lm.get_name().lower().startswith("m_mask_"):
                        bad_slots.append((a.get_actor_label(), "landscape", lm.get_name()))
                except Exception:
                    pass
        if bad_slots:
            err("reset_scene: REFUSING TO PROCEED — scene has mask materials "
                "assigned but _SAVED_MATERIALS is empty (probably after a "
                "module reload from a previous crashed run).")
            for lbl, slot, mat in bad_slots:
                err(f"  {lbl}  slot={slot}  current={mat}")
            err("  RECOVERY: paste the find_asset_by_name snippet into Python "
                "console to restore originals, then re-run. Rendering anything "
                "in this state would overwrite RGB images with mask renders.")
            raise RuntimeError(
                "reset_scene refused to proceed: scene has mask materials "
                "assigned with no saved record to restore. See log above.")

    # 4) Drop the in-memory atmosphere-actor record (nothing to restore now)
    global _HIDDEN_ACTORS
    _HIDDEN_ACTORS = []


# ════════════════════════════════════════════════════════════════════════════
# Movie Render Queue
# ════════════════════════════════════════════════════════════════════════════

def _ensure_dir(p):
    if not os.path.isdir(p):
        os.makedirs(p, exist_ok=True)


def build_mrq_job(job_name, output_subdir, unlit=False, spatial_samples=1):
    """Add a new MRQ job for the configured LevelSequence and return it."""
    queue = unreal.get_editor_subsystem(unreal.MoviePipelineQueueSubsystem).get_queue()

    job = queue.allocate_new_job(unreal.MoviePipelineExecutorJob)
    job.sequence = unreal.SoftObjectPath(LEVEL_SEQUENCE_PATH)
    job.map      = unreal.SoftObjectPath(LEVEL_MAP_PATH)
    job.job_name = job_name

    cfg = job.get_configuration()

    # Output
    out = cfg.find_or_add_setting_by_class(unreal.MoviePipelineOutputSetting)
    out_dir = os.path.join(OUTPUT_DIR, output_subdir)
    _ensure_dir(out_dir)
    out.output_directory     = unreal.DirectoryPath(out_dir)
    out.file_name_format     = "{frame_number_rel}"
    out.output_resolution    = unreal.IntPoint(RENDER_WIDTH, RENDER_HEIGHT)
    out.override_existing_output = True
    out.zero_pad_frame_numbers = 4

    # PNG format
    cfg.find_or_add_setting_by_class(unreal.MoviePipelineImageSequenceOutput_PNG)

    # Render pass
    if unlit:
        cfg.find_or_add_setting_by_class(unreal.MoviePipelineDeferredPass_Unlit)
    else:
        cfg.find_or_add_setting_by_class(unreal.MoviePipelineDeferredPassBase)

    # Anti-aliasing
    aa = cfg.find_or_add_setting_by_class(unreal.MoviePipelineAntiAliasingSetting)
    if unlit:
        # Mask: NO antialiasing so label values stay discrete
        aa.spatial_sample_count   = 1
        aa.temporal_sample_count  = 1
        aa.anti_aliasing_method   = unreal.AntiAliasingMethod.AAM_NONE
        aa.override_anti_aliasing = True
    else:
        aa.spatial_sample_count   = spatial_samples
        aa.temporal_sample_count  = 1
        # Keep engine TAA off — it can blur edges across frames
        aa.anti_aliasing_method   = unreal.AntiAliasingMethod.AAM_NONE
        aa.override_anti_aliasing = True

    # Game-override forces quality settings to max while rendering
    cfg.find_or_add_setting_by_class(unreal.MoviePipelineGameOverrideSetting)

    # Console variables — for the mask pass we disable the filmic tone mapper
    # and auto-exposure so emissive-Unlit values pass through linearly, then
    # sRGB-encode to the values we expect (155 / 212 / 255). Without this,
    # MRQ compresses bright values together and wood + foliage both land at
    # sRGB 235 — indistinguishable.
    if unlit:
        cvars = cfg.find_or_add_setting_by_class(unreal.MoviePipelineConsoleVariableSetting)
        cvars_dict = {
            "r.TonemapperFilm":              0.0,   # filmic tone curve OFF
            "r.EyeAdaptationQuality":        0.0,   # auto-exposure OFF
            "r.Tonemapper.GrainQuantization":0.0,
            "r.Tonemapper.Sharpen":          0.0,
            "r.BloomQuality":                0.0,
            "r.DepthOfFieldQuality":         0.0,
            "r.MotionBlurQuality":           0.0,
            "r.MotionBlur.Amount":           0.0,
            "r.LensFlareQuality":            0.0,
            "r.AmbientOcclusionLevels":      0.0,
            "r.SceneColorFringeQuality":     0.0,
            "r.LocalExposure.Method":        0.0,
        }
        # UE 5.5+: direct assignment to `console_variables` is deprecated. Use
        # the AddOrUpdateConsoleVariable() method.
        # UE 5.3-5.4: console_variables = Array[MoviePipelineConsoleVariableEntry]
        # UE ≤ 5.2:  console_variables = dict[str, float]
        # Try in order most-modern → oldest.
        applied = False
        if hasattr(cvars, "add_or_update_console_variable"):
            try:
                for k, v in cvars_dict.items():
                    cvars.add_or_update_console_variable(k, float(v))
                applied = True
            except Exception as e:
                warn(f"add_or_update_console_variable failed: {e}")
        if not applied:
            try:
                entries = [unreal.MoviePipelineConsoleVariableEntry(name=k, value=v)
                           for k, v in cvars_dict.items()]
                cvars.console_variables = entries
                applied = True
            except (TypeError, AttributeError, DeprecationWarning):
                pass
        if not applied:
            try:
                cvars.console_variables = cvars_dict
                applied = True
            except (TypeError, AttributeError, DeprecationWarning) as e:
                warn(f"could not set MRQ console variables: {e}")

    log(f"queued job: {job_name}  →  {out_dir}  ({'unlit' if unlit else 'rgb'})")
    return job


def execute_queue_with_callbacks(on_finished, on_errored=None):
    """Instantiate a PIE executor, attach delegates BEFORE starting the render,
    and stash the executor in a module-level global so Python doesn't garbage-
    collect it mid-render (which silently drops the delegates).

    Returns the executor instance."""
    executor = unreal.new_object(unreal.MoviePipelinePIEExecutor)

    # UE delegate signatures (UE 5.x reflection requires exact arity):
    #   on_executor_finished_delegate(executor, success: bool)
    #   on_executor_errored_delegate(executor, pipeline_with_error, fatal, error_text)
    def _finished_trampoline(exec_inst, success):
        log(f"[delegate] on_executor_finished  success={success}")
        try:
            on_finished(exec_inst, success)
        except Exception as e:
            err(f"on_finished callback raised: {e}")
            import traceback
            traceback.print_exc()

    def _errored_trampoline(exec_inst, pipeline_with_error, fatal, error_text):
        err(f"[delegate] on_executor_errored  fatal={fatal}  text={error_text}")
        if on_errored:
            try:
                on_errored(exec_inst, pipeline_with_error, fatal, error_text)
            except Exception as e:
                err(f"on_errored callback raised: {e}")

    executor.on_executor_finished_delegate.add_callable_unique(_finished_trampoline)
    executor.on_executor_errored_delegate.add_callable_unique(_errored_trampoline)

    # Park a global ref so Python GC doesn't free the executor
    global _ACTIVE_EXECUTOR
    _ACTIVE_EXECUTOR = executor

    queue_subsystem = unreal.get_editor_subsystem(unreal.MoviePipelineQueueSubsystem)
    queue_subsystem.render_queue_with_executor_instance(executor)
    return executor


# Module-level pin to prevent Python from GC'ing the running executor (which
# would silently drop the on_finished delegate and the mask pass would never fire).
_ACTIVE_EXECUTOR = None


# ════════════════════════════════════════════════════════════════════════════
# Discovery report
# ════════════════════════════════════════════════════════════════════════════

def print_discovery_report():
    log("=" * 70)
    log(f"LEVEL_MAP_PATH      : {LEVEL_MAP_PATH}")
    log(f"LEVEL_SEQUENCE_PATH : {LEVEL_SEQUENCE_PATH}")
    log(f"OUTPUT_DIR          : {OUTPUT_DIR}")
    log(f"RENDER              : {RENDER_WIDTH}×{RENDER_HEIGHT}  RGB_SS={RGB_SPATIAL_SAMPLES}")
    log("=" * 70)

    trees = find_actors_by_patterns(TREE_ACTOR_NAME_PATTERNS)
    log(f"tree actor(s) ({len(trees)}):")
    for t in trees:
        log(f"  {t.get_actor_label()}  [{t.get_class().get_name()}]")
        smc = get_static_mesh_component(t)
        if smc:
            slot_names = get_slot_names(smc)
            for i in range(smc.get_num_materials()):
                m = smc.get_material(i)
                sname = slot_names[i] if i < len(slot_names) else "?"
                cls = classify_slot(m, slot_name=sname)
                cur = m.get_name() if m else "<None>"
                marker = "  ⚠ ALREADY MASK" if cur.lower().startswith("m_mask_") else ""
                log(f"    slot {i:2d}  [{sname:25s}]  current={cur:25s}  → {cls}{marker}")

    landscape_actors = [a for a in get_all_actors() if isinstance(a, unreal.LandscapeProxy)]
    log(f"ground candidate(s) — Landscape/Proxy by class ({len(landscape_actors)}):")
    for a in landscape_actors:
        log(f"  {a.get_actor_label()}  [{a.get_class().get_name()}]")
    if not landscape_actors:
        log("  (none — will try static-mesh ground fallback by name:)")
        for name in GROUND_ACTOR_NAMES:
            a = find_actor_exact(name)
            if a:
                log(f"  {a.get_actor_label()}  [{a.get_class().get_name()}]")

    log("will hide during mask pass:")
    for name in HIDE_DURING_MASK:
        a = find_actor_exact(name)
        if a:
            log(f"  {a.get_actor_label()}  [{a.get_class().get_name()}]")
    log("=" * 70)


# ════════════════════════════════════════════════════════════════════════════
# Orchestration (callback-chained: RGB → swap materials → Mask → restore)
# ════════════════════════════════════════════════════════════════════════════

def _on_rgb_finished(executor, success):
    log(f"RGB pass finished  success={success}")
    if not success:
        err("RGB pass failed — aborting before mask pass")
        return

    log("--- swapping materials for mask pass ---")
    if not swap_to_mask_materials():
        err("material swap failed — aborting")
        return
    hide_atmosphere_actors(hide=True)
    spawn_no_tonemap_volume()

    log("--- PASS 2: mask render ---")
    queue = unreal.get_editor_subsystem(unreal.MoviePipelineQueueSubsystem).get_queue()
    queue.delete_all_jobs()
    build_mrq_job("mask_pass", "masks", unlit=True, spatial_samples=1)

    execute_queue_with_callbacks(_on_mask_finished)
    log("mask executor started — restore will happen automatically on completion")


def _on_mask_finished(executor, success):
    log(f"mask pass finished  success={success}")
    log("--- restoring materials + un-hiding atmosphere + removing PPV ---")
    restore_materials()
    hide_atmosphere_actors(hide=False)
    destroy_no_tonemap_volume()
    log("=" * 70)
    log("ALL DONE ✓  RGB → {}/images   masks → {}/masks".format(OUTPUT_DIR, OUTPUT_DIR))
    log("=" * 70)


def main():
    # Always start clean — if a previous run crashed mid-pass, the scene may
    # still have swapped materials, hidden atmosphere, or a leftover PPV.
    # reset_scene() is idempotent: safe to call on a fresh scene too.
    log("--- pre-flight: reset_scene() ---")
    reset_scene()

    print_discovery_report()
    if DRY_RUN:
        log("DRY_RUN = True — exiting without rendering")
        return

    # Sanity: confirm the assets actually exist before queueing
    if not unreal.EditorAssetLibrary.does_asset_exist(LEVEL_SEQUENCE_PATH.split('.')[0]):
        err(f"LevelSequence not found: {LEVEL_SEQUENCE_PATH}")
        return
    if not unreal.EditorAssetLibrary.does_asset_exist(LEVEL_MAP_PATH.split('.')[0]):
        err(f"Level map not found: {LEVEL_MAP_PATH}")
        return

    queue = unreal.get_editor_subsystem(unreal.MoviePipelineQueueSubsystem).get_queue()
    queue.delete_all_jobs()

    log("--- PASS 1: RGB render ---")
    build_mrq_job("rgb_pass", "images", unlit=False, spatial_samples=RGB_SPATIAL_SAMPLES)

    execute_queue_with_callbacks(_on_rgb_finished)
    log("RGB executor started. Mask pass will follow automatically on completion.")


if __name__ == "__main__":
    main()

main()
