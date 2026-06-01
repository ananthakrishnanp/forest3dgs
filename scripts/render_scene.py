"""
UE5 Orbital Render Pipeline — Path-Traced RGB + Ground-Truth Semantic Masks
============================================================================
Run via: Tools > Execute Python Script  (or py "path/to/render_scene.py")

300 images × 2 passes (RGB path-traced + mask material-swap) = 600 renders.

Outputs:
  <OUTPUT_DIR>/images/0000.png … 0299.png   (path-traced RGB, 4096×4096)
  <OUTPUT_DIR>/masks/0000.png  … 0299.png   (UE greyscale masks, RGBA)

Mask greyscale values (sRGB after gamma):
    0   = sky/background      (no material)
  155   = ground              (M_Mask_Ground,  linear 0.333)
  212   = trunk/wood          (M_Mask_Wood,    linear 0.667)
  255   = foliage/leaves      (M_Mask_Foliage, linear 1.0)

BEFORE RUNNING:
  1. Enable ray tracing in Project Settings:
     Edit > Project Settings > Engine > Rendering > Hardware Ray Tracing
     - Check "Support Hardware Ray Tracing"
     - Check "Use Hardware Ray Tracing when available"
     - Restart editor if prompted
  2. Verify mask material paths match your Content Browser (see config below).
  3. On Mac/Metal: path tracing is unsupported — falls back to rasterised mode.

TO STOP mid-render:  paste in UE console →  renderer.tick_handle = None
"""

import unreal
import math
import os

# ── RGB RENDER CONFIG (from cam_old.py — the version that produced good splats)
OUTPUT_DIR = "./data/synthetic/eucalyptus_02"
RENDER_SIZE = 4096

NUM_YAW_STEPS    = 20
PITCH_ANGLES     = [-5, 5, 20, 40, 65]
CAMERA_DISTANCES = [2500, 3500, 4500]
# Total: 20 × 5 × 3 = 300 images

PATH_TRACING_SPP     = 128    # 64=good  128=excellent  256=overkill
FRAMES_BETWEEN_SHOTS = 60     # ticks for path-tracer convergence
FRAMES_SETTLE_MASK   = 30     # ticks for unlit mask (no PT needed)

# Tree look-at target (UE coordinates, cm)
TREE_X  = 0.0
TREE_Y  = 0.0
TREE_Z  = 0.0
FOCUS_Z = 800.0


# ── MASK PASS CONFIG ─────────────────────────────────────────────────────────

TREE_ACTOR_NAME     = "SM_Tree_M_02"
GROUND_ACTOR_NAME   = "Landscape"
GROUND_IS_LANDSCAPE = True

# Actors hidden during mask pass (atmosphere contaminates greyscale)
HIDE_DURING_MASK = [
    "ExponentialHeightFog",
    "VolumetricCloud",
    "SkyAtmosphere",
    "SkyLight",
    "SM_SkySphere",
]

# Actors hidden during ALL renders (RGB + mask)
HIDE_DURING_RENDER = [
    "CameraActor",
    "PlayerStart",
]

# Mask material paths (Content Browser — must exist in your UE project)
MASK_GROUND_PATH  = "/Game/StarterContent/Materials/M_Mask_Ground"
MASK_WOOD_PATH    = "/Game/StarterContent/Materials/M_Mask_Wood"
MASK_FOLIAGE_PATH = "/Game/StarterContent/Materials/M_Mask_Foilage"   # sic

# SM_Tree_M_02 material slot → mask material
TREE_SLOT_TO_MASK = {
    0: MASK_WOOD_PATH,      # Tile  → trunk bark
    1: MASK_WOOD_PATH,      # Base  → trunk base
    2: MASK_FOLIAGE_PATH,   # Leaves
    3: MASK_FOLIAGE_PATH,   # Billboard
}


# ── HELPERS ──────────────────────────────────────────────────────────────────

def _world():
    return unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()


def exec_console(cmd):
    unreal.SystemLibrary.execute_console_command(_world(), cmd)


def get_all_actors():
    return unreal.get_editor_subsystem(unreal.EditorActorSubsystem).get_all_level_actors()


def get_actor_by_name(name):
    for a in get_all_actors():
        if a.get_actor_label() == name or a.get_name() == name:
            return a
    return None


def get_actors_by_names(names):
    result = {}
    for a in get_all_actors():
        lbl = a.get_actor_label()
        iname = a.get_name()
        for n in names:
            if lbl == n or iname == n:
                result[n] = a
    for n in names:
        if n not in result:
            result[n] = None
    return result


# ── CAMERA ───────────────────────────────────────────────────────────────────

def build_shot_list():
    focus    = unreal.Vector(TREE_X, TREE_Y, FOCUS_Z)
    yaw_step = 360.0 / NUM_YAW_STEPS
    shots    = []

    for dist in CAMERA_DISTANCES:
        for pitch_deg in PITCH_ANGLES:
            pitch_rad = math.radians(pitch_deg)
            cos_p     = math.cos(pitch_rad)
            sin_p     = math.sin(pitch_rad)

            for i in range(NUM_YAW_STEPS):
                yaw_deg = i * yaw_step
                yaw_rad = math.radians(yaw_deg)

                cam_x = TREE_X + dist * cos_p * math.cos(yaw_rad)
                cam_y = TREE_Y + dist * cos_p * math.sin(yaw_rad)
                cam_z = FOCUS_Z + dist * sin_p
                cam_z = max(cam_z, 50.0)

                cam_loc  = unreal.Vector(cam_x, cam_y, cam_z)
                look_rot = unreal.MathLibrary.find_look_at_rotation(cam_loc, focus)

                shots.append({
                    "loc":   cam_loc,
                    "rot":   look_rot,
                    "dist":  dist,
                    "yaw":   yaw_deg,
                    "pitch": pitch_deg,
                })

    return shots


def create_render_camera():
    subsystem = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)

    for a in subsystem.get_all_level_actors():
        if a.get_actor_label() == "GsplatRenderCam":
            a.destroy_actor()

    cam = subsystem.spawn_actor_from_class(
        unreal.CineCameraActor,
        unreal.Vector(TREE_X, TREE_Y, 500),
    )
    cam.set_actor_label("GsplatRenderCam")

    # Disable DOF — everything sharp
    cine = cam.get_cine_camera_component()
    if cine:
        cine.set_editor_property("current_aperture", 22.0)
        fs = cine.get_editor_property("focus_settings")
        fs.focus_method = unreal.CameraFocusMethod.DISABLE
        cine.set_editor_property("focus_settings", fs)

    unreal.log("Created GsplatRenderCam (DOF disabled, f/22)")
    return cam


# ── RENDER-MODE SWITCHES ─────────────────────────────────────────────────────

def freeze_wind():
    exec_console("r.ShaderPipelines.ForceSimpleWPO 1")
    exec_console("FoliageWind.Strength 0")
    unreal.log("Wind frozen (WPO disabled)")


def enable_path_tracing():
    """Actual path tracing — the mode that produced good splats."""
    cmds = [
        "r.RayTracing.ForceAllRayTracingEffects 1",
        "viewmode pathtracing",
        "r.PathTracing.MaxBounces 32",
        f"r.PathTracing.SamplesPerPixel {PATH_TRACING_SPP}",
        "r.PathTracing.Denoiser 1",
        "r.MotionBlurQuality 0",
        "r.DepthOfFieldQuality 0",
        "r.SceneColorFringeQuality 0",
        "r.LensFlareQuality 0",
        "r.Tonemapper.GrainQuantization 0",
        "sg.TextureQuality 4",
        "sg.EffectsQuality 4",
        "sg.FoliageQuality 4",
        "sg.ShadowQuality 4",
        "sg.ViewDistanceQuality 4",
        "sg.PostProcessQuality 4",
        "r.ForceLOD 0",
        "foliage.ForceLOD 0",
        "r.ScreenPercentage 100",
    ]
    for c in cmds:
        exec_console(c)
    unreal.log(f"Path tracing: {PATH_TRACING_SPP} SPP, 32 bounces, denoiser ON")


def setup_mask_render():
    """Switch to unlit mode — disable all lighting/atmosphere for clean masks."""
    # Exit path tracing first (mask doesn't need it)
    exec_console("viewmode lit")
    cmds = [
        "ShowFlag.Lighting 0",
        "ShowFlag.Fog 0",
        "ShowFlag.VolumetricFog 0",
        "ShowFlag.AtmosphericFog 0",
        "ShowFlag.DynamicShadows 0",
        "ShowFlag.AmbientOcclusion 0",
        "ShowFlag.GlobalIllumination 0",
        "ShowFlag.ReflectionEnvironment 0",
        "ShowFlag.Bloom 0",
        "ShowFlag.ToneCurve 0",
        "ShowFlag.EyeAdaptation 0",
        "ShowFlag.ColorGrading 0",
        "ShowFlag.PostProcessing 0",
    ]
    for c in cmds:
        exec_console(c)


def restore_path_tracing():
    """Re-enable path tracing + ShowFlags for the next RGB pass."""
    cmds = [
        "ShowFlag.Lighting 1",
        "ShowFlag.Fog 1",
        "ShowFlag.VolumetricFog 1",
        "ShowFlag.AtmosphericFog 1",
        "ShowFlag.DynamicShadows 1",
        "ShowFlag.AmbientOcclusion 1",
        "ShowFlag.GlobalIllumination 1",
        "ShowFlag.ReflectionEnvironment 1",
        "ShowFlag.Bloom 1",
        "ShowFlag.ToneCurve 1",
        "ShowFlag.EyeAdaptation 1",
        "ShowFlag.ColorGrading 1",
        "ShowFlag.PostProcessing 1",
    ]
    for c in cmds:
        exec_console(c)
    exec_console("viewmode pathtracing")


def restore_editor_defaults():
    """Restore editor to normal after full render is done."""
    cmds = [
        "viewmode lit",
        "r.RayTracing.ForceAllRayTracingEffects -1",
        "r.ScreenPercentage 100",
        "r.AntiAliasingMethod 2",
        "r.BloomQuality 5",
        "r.DepthOfFieldQuality 2",
        "r.MotionBlurQuality 4",
        "r.SceneColorFringeQuality 1",
        "r.LensFlareQuality 2",
        "r.Tonemapper.GrainQuantization 1",
        "r.ShaderPipelines.ForceSimpleWPO 0",
        "ShowFlag.Lighting 1",
        "ShowFlag.Fog 1",
        "ShowFlag.VolumetricFog 1",
        "ShowFlag.AtmosphericFog 1",
        "ShowFlag.DynamicShadows 1",
        "ShowFlag.AmbientOcclusion 1",
        "ShowFlag.GlobalIllumination 1",
        "ShowFlag.ReflectionEnvironment 1",
        "ShowFlag.ToneCurve 1",
        "ShowFlag.EyeAdaptation 1",
        "ShowFlag.ColorGrading 1",
        "ShowFlag.PostProcessing 1",
    ]
    for c in cmds:
        exec_console(c)
    unreal.log("Editor settings restored to defaults")


# ── STATE-MACHINE RENDERER ───────────────────────────────────────────────────

class Renderer:
    """
    Two-pass per-shot state machine:

      move_rgb  → settle_rgb  → capture_rgb  → wait_rgb
                → setup_mask  → settle_mask  → capture_mask → wait_mask
                → restore     → (next shot)
    """

    def __init__(self, camera, shots, tree_actor, ground_actor,
                 scene_actors, tree_originals, ground_originals,
                 mask_mats, mask_ground_mat):
        self.camera          = camera
        self.shots           = shots
        self.tree_actor      = tree_actor
        self.ground_actor    = ground_actor
        self.scene_actors    = scene_actors
        self.tree_originals  = tree_originals
        self.ground_originals = ground_originals
        self.mask_mats       = mask_mats
        self.mask_ground_mat = mask_ground_mat

        self.current_index    = 0
        self.frame_counter    = 0
        self.state            = "move_rgb"
        self.tick_handle      = None
        self.waiting_for_file = None
        self.saved_rgb        = 0
        self.saved_mask       = 0

    def start(self):
        os.makedirs(os.path.join(OUTPUT_DIR, "images"), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DIR, "masks"),  exist_ok=True)

        freeze_wind()
        enable_path_tracing()

        # Hide actors that shouldn't appear in any render
        self.render_hide_actors = get_actors_by_names(HIDE_DURING_RENDER)
        for name in HIDE_DURING_RENDER:
            actor = self.render_hide_actors.get(name)
            if actor:
                actor.set_is_temporarily_hidden_in_editor(True)
                unreal.log(f"  Hidden for render: {name}")

        total = len(self.shots)
        unreal.log("=" * 60)
        unreal.log(f"ORBITAL RENDER: {total} views × 2 passes = {total * 2} captures")
        unreal.log(f"  RGB:    path-traced {PATH_TRACING_SPP} SPP, {RENDER_SIZE}×{RENDER_SIZE}")
        unreal.log(f"  Mask:   unlit material swap → greyscale")
        unreal.log(f"  Wind:   FROZEN")
        unreal.log(f"  Output: {OUTPUT_DIR}")
        unreal.log(f"  TO STOP: renderer.tick_handle = None")
        unreal.log("=" * 60)

        self.tick_handle = unreal.register_slate_post_tick_callback(self._on_tick)

    def _on_tick(self, delta_time):
        if self.tick_handle is None:
            unreal.log("Render stopped by user.")
            self._cleanup()
            return

        if self.current_index >= len(self.shots):
            self._finish()
            return

        idx   = self.current_index
        total = len(self.shots)
        shot  = self.shots[idx]
        frame_name = f"{idx:04d}"

        # ── MOVE FOR RGB ──────────────────────────────────────────────
        if self.state == "move_rgb":
            self.camera.set_actor_location(shot["loc"], False, False)
            self.camera.set_actor_rotation(shot["rot"], False)
            unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).pilot_level_actor(self.camera)
            self.frame_counter = 0
            self.state = "settle_rgb"
            unreal.log(f"\n[{idx+1}/{total}] frame {frame_name} — RGB "
                       f"(d={shot['dist']}  yaw={shot['yaw']:.0f}  pitch={shot['pitch']})")

        # ── WAIT FOR PATH TRACER TO CONVERGE ─────────────────────────
        elif self.state == "settle_rgb":
            self.frame_counter += 1
            if self.frame_counter >= FRAMES_BETWEEN_SHOTS:
                self.state = "capture_rgb"

        # ── CAPTURE RGB ───────────────────────────────────────────────
        elif self.state == "capture_rgb":
            rgb_path = os.path.join(OUTPUT_DIR, "images", f"{frame_name}.png")
            if os.path.exists(rgb_path):
                os.remove(rgb_path)
            exec_console(f'HighResShot {RENDER_SIZE}x{RENDER_SIZE} filename="{rgb_path}"')
            self.waiting_for_file = rgb_path
            self.frame_counter    = 0
            self.state = "wait_rgb"

        # ── WAIT FOR RGB FILE ─────────────────────────────────────────
        elif self.state == "wait_rgb":
            self.frame_counter += 1
            if self.waiting_for_file and os.path.exists(self.waiting_for_file):
                kb = os.path.getsize(self.waiting_for_file) / 1024
                unreal.log(f"  RGB saved  ({kb:.0f} KB)")
                self.saved_rgb       += 1
                self.waiting_for_file = None
                self.state = "setup_mask"
            elif self.frame_counter >= 300:
                unreal.log_warning(f"  RGB TIMEOUT — continuing")
                self.waiting_for_file = None
                self.state = "setup_mask"

        # ── SWAP MATERIALS & HIDE ATMOSPHERE ─────────────────────────
        elif self.state == "setup_mask":
            # Hide atmosphere/fog/sky
            for name in HIDE_DURING_MASK:
                actor = self.scene_actors.get(name)
                if actor:
                    actor.set_is_temporarily_hidden_in_editor(True)

            # Switch to unlit mode (exit path tracing)
            setup_mask_render()

            # Swap tree materials
            if self.tree_actor:
                mesh = self.tree_actor.static_mesh_component
                for slot_idx, mat in self.mask_mats.items():
                    if mat:
                        mesh.set_material(slot_idx, mat)

            # Swap ground material
            if self.ground_actor and self.mask_ground_mat:
                if GROUND_IS_LANDSCAPE:
                    self.ground_actor.set_editor_property("landscape_material", self.mask_ground_mat)
                else:
                    gmesh = self.ground_actor.static_mesh_component
                    for i in range(gmesh.get_num_materials()):
                        gmesh.set_material(i, self.mask_ground_mat)

            self.frame_counter = 0
            self.state = "settle_mask"
            unreal.log(f"  Mask setup (materials swapped)")

        # ── WAIT FOR UNLIT SCENE TO RENDER ───────────────────────────
        elif self.state == "settle_mask":
            self.frame_counter += 1
            if self.frame_counter >= FRAMES_SETTLE_MASK:
                self.state = "capture_mask"

        # ── CAPTURE MASK ──────────────────────────────────────────────
        elif self.state == "capture_mask":
            mask_path = os.path.join(OUTPUT_DIR, "masks", f"{frame_name}.png")
            if os.path.exists(mask_path):
                os.remove(mask_path)
            exec_console(f'HighResShot {RENDER_SIZE}x{RENDER_SIZE} filename="{mask_path}"')
            self.waiting_for_file = mask_path
            self.frame_counter    = 0
            self.state = "wait_mask"

        # ── WAIT FOR MASK FILE ────────────────────────────────────────
        elif self.state == "wait_mask":
            self.frame_counter += 1
            if self.waiting_for_file and os.path.exists(self.waiting_for_file):
                kb = os.path.getsize(self.waiting_for_file) / 1024
                unreal.log(f"  Mask saved ({kb:.0f} KB)")
                self.saved_mask      += 1
                self.waiting_for_file = None
                self.state = "restore"
            elif self.frame_counter >= 300:
                unreal.log_warning(f"  Mask TIMEOUT — continuing")
                self.waiting_for_file = None
                self.state = "restore"

        # ── RESTORE FOR NEXT VIEW ─────────────────────────────────────
        elif self.state == "restore":
            # Restore tree materials
            if self.tree_actor:
                mesh = self.tree_actor.static_mesh_component
                for i, mat in enumerate(self.tree_originals):
                    mesh.set_material(i, mat)

            # Restore ground material
            if self.ground_actor and self.ground_originals is not None:
                if GROUND_IS_LANDSCAPE:
                    self.ground_actor.set_editor_property("landscape_material", self.ground_originals)
                else:
                    gmesh = self.ground_actor.static_mesh_component
                    for i, mat in enumerate(self.ground_originals):
                        gmesh.set_material(i, mat)

            # Unhide atmosphere
            for name in HIDE_DURING_MASK:
                actor = self.scene_actors.get(name)
                if actor:
                    actor.set_is_temporarily_hidden_in_editor(False)

            # Re-enable path tracing for next RGB
            restore_path_tracing()

            pct = (idx + 1) * 100 // total
            unreal.log(f"  [{idx+1}/{total}] ({pct}%) complete")

            self.current_index += 1
            self.frame_counter  = 0
            self.state = "move_rgb"

    def _cleanup(self):
        """Restore everything — safe to call mid-run."""
        unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).eject_pilot_level_actor()

        # Restore tree materials
        if self.tree_actor:
            mesh = self.tree_actor.static_mesh_component
            for i, mat in enumerate(self.tree_originals):
                mesh.set_material(i, mat)

        # Restore ground material
        if self.ground_actor and self.ground_originals is not None:
            if GROUND_IS_LANDSCAPE:
                self.ground_actor.set_editor_property("landscape_material", self.ground_originals)
            else:
                gmesh = self.ground_actor.static_mesh_component
                for i, mat in enumerate(self.ground_originals):
                    gmesh.set_material(i, mat)

        # Unhide all hidden actors
        for name in HIDE_DURING_MASK:
            actor = self.scene_actors.get(name)
            if actor:
                actor.set_is_temporarily_hidden_in_editor(False)
        if hasattr(self, 'render_hide_actors'):
            for name in HIDE_DURING_RENDER:
                actor = self.render_hide_actors.get(name)
                if actor:
                    actor.set_is_temporarily_hidden_in_editor(False)

        restore_editor_defaults()
        self.camera.destroy_actor()

    def _finish(self):
        if self.tick_handle:
            unreal.unregister_slate_post_tick_callback(self.tick_handle)
            self.tick_handle = None

        self._cleanup()

        total = len(self.shots)
        unreal.log("\n" + "=" * 60)
        unreal.log("RENDER COMPLETE")
        unreal.log(f"  Views:   {total}")
        unreal.log(f"  RGB:     {self.saved_rgb}/{total}  →  {OUTPUT_DIR}/images/")
        unreal.log(f"  Masks:   {self.saved_mask}/{total}  →  {OUTPUT_DIR}/masks/")
        if self.saved_rgb < total or self.saved_mask < total:
            unreal.log_warning(f"  MISSING: {total - self.saved_rgb} RGB, "
                               f"{total - self.saved_mask} masks")
        unreal.log("=" * 60)

        # Log camera positions
        unreal.log("── Camera positions (UE coords, cm) ──")
        for i, shot in enumerate(self.shots):
            loc = shot["loc"]
            unreal.log(f"  {i:04d}  x={loc.x:.1f}  y={loc.y:.1f}  z={loc.z:.1f}")


# ── RUN ──────────────────────────────────────────────────────────────────────

def main():
    unreal.log("=" * 60)
    unreal.log("INITIALISING ORBITAL RENDER PIPELINE")
    unreal.log("=" * 60)

    # Find scene actors
    tree_actor   = get_actor_by_name(TREE_ACTOR_NAME)
    ground_actor = get_actor_by_name(GROUND_ACTOR_NAME)
    scene_actors = get_actors_by_names(HIDE_DURING_MASK)

    if not tree_actor:
        unreal.log_error(f"Tree actor '{TREE_ACTOR_NAME}' not found — aborting.")
        return

    # Store original materials
    tree_mesh      = tree_actor.static_mesh_component
    tree_originals = [tree_mesh.get_material(i) for i in range(tree_mesh.get_num_materials())]

    ground_originals = None
    if ground_actor:
        if GROUND_IS_LANDSCAPE:
            ground_originals = ground_actor.get_editor_property("landscape_material")
        else:
            gmesh = ground_actor.static_mesh_component
            ground_originals = [gmesh.get_material(i) for i in range(gmesh.get_num_materials())]

    # Pre-load mask materials
    mask_ground_mat = unreal.EditorAssetLibrary.load_asset(MASK_GROUND_PATH)
    mask_mats = {}
    for slot_idx, path in TREE_SLOT_TO_MASK.items():
        mat = unreal.EditorAssetLibrary.load_asset(path)
        if mat:
            mask_mats[slot_idx] = mat
        else:
            unreal.log_warning(f"Could not load mask material: {path}")

    # Build shots and camera
    shots  = build_shot_list()
    camera = create_render_camera()

    unreal.log(f"Tree:    {TREE_ACTOR_NAME}  ({len(tree_originals)} material slots)")
    unreal.log(f"Ground:  {GROUND_ACTOR_NAME or 'not found'}")
    unreal.log(f"Shots:   {len(shots)}  "
               f"({len(CAMERA_DISTANCES)} dist × {len(PITCH_ANGLES)} pitch × {NUM_YAW_STEPS} yaw)")

    global renderer
    renderer = Renderer(
        camera=camera,
        shots=shots,
        tree_actor=tree_actor,
        ground_actor=ground_actor,
        scene_actors=scene_actors,
        tree_originals=tree_originals,
        ground_originals=ground_originals,
        mask_mats=mask_mats,
        mask_ground_mat=mask_ground_mat,
    )
    unreal._renderer = renderer
    renderer.start()


main()
