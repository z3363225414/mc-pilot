"""
Master Blender 4.2 Scene Builder & Renderer for the 20-second Minecraft 3D Adventure Pilot.

Usage:
  1. Build scene & save .blend (optional) + render preview stills locally on GPU (RTX 3050):
     blender --background --python blender_src/build_scene.py -- --mode preview --device CUDA
  2. Render exact frame range (used by 20-way GitHub Actions cloud matrix on CPU Cycles!):
     blender --background --python blender_src/build_scene.py -- --mode range --start 1 --end 60 --device CPU --samples 36
"""
import argparse
import json
import math
import os
import sys

import bpy

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(THIS_DIR)
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from textures import generate_all_textures
from rig_mc import (
    build_mc_hero,
    build_ruin_skeleton,
    build_voxel_sword,
    build_voxel_torch,
    build_voxel_bow,
    build_voxel_arrow,
)
from world_ruin import build_ruin_world
from animate_pilot import (
    FPS,
    TOTAL_FRAMES,
    animate_jesse,
    animate_petra,
    animate_steve,
    animate_skeletons,
    animate_vfx,
    build_and_animate_cameras,
    smooth_all_fcurves,
)


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["preview", "range", "build_only"], default="preview")
    p.add_argument("--device", choices=["CPU", "CUDA", "OPTIX"], default="CPU")
    p.add_argument("--samples", type=int, default=36)
    p.add_argument("--start", type=int, default=1)
    p.add_argument("--end", type=int, default=TOTAL_FRAMES)
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--outdir", type=str, default=os.path.join(ROOT_DIR, "renders"))
    p.add_argument("--frames", type=str, default="90,340,490,575,675,755,965,1140")
    p.add_argument("--save-blend", type=str, default="")
    return p.parse_args(argv)


def configure_cycles(scene, device_pref="CPU", samples=36):
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100
    scene.render.fps = FPS
    scene.frame_start = 1
    scene.frame_end = TOTAL_FRAMES

    # Cinema Motion Blur (authentic 180-degree film shutter!)
    scene.render.use_motion_blur = True
    scene.render.motion_blur_shutter = 0.45

    # AgX Cinema Color Management (rich filmic highlights on torches & glowing swords!)
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    scene.view_settings.exposure = 0.25

    # Cycles quality vs speed sweet spot (OIDN denoising + smart bounce caps)
    c = scene.cycles
    c.samples = samples
    c.use_adaptive_sampling = True
    c.adaptive_threshold = 0.035
    c.use_denoising = True
    try:
        c.denoiser = "OPENIMAGEDENOISE"
        c.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    except Exception:
        pass
    c.max_bounces = 3
    c.diffuse_bounces = 2
    c.glossy_bounces = 1
    c.transmission_bounces = 1
    c.volume_bounces = 0
    c.transparent_max_bounces = 3
    c.caustics_reflective = False
    c.caustics_refractive = False
    c.sample_clamp_indirect = 6.0

    # Configure GPU if requested & available
    c.device = "CPU"
    if device_pref in ("CUDA", "OPTIX"):
        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            prefs.compute_device_type = device_pref
            prefs.get_devices()
            found_gpu = False
            for d in prefs.devices:
                if d.type == device_pref:
                    d.use = True
                    found_gpu = True
                else:
                    d.use = False
            if found_gpu:
                c.device = "GPU"
                print(f"[CYCLES] Using GPU acceleration ({device_pref})")
            else:
                print(f"[CYCLES] No {device_pref} GPU found, falling back to CPU")
        except Exception as e:
            print(f"[CYCLES] GPU setup warning ({e}), using CPU")

    # Enable Cycles Mist Pass for silky zero-noise cinema atmospheric depth fog!
    scene.view_layers[0].use_pass_mist = True
    scene.world.mist_settings.start = 3.5
    scene.world.mist_settings.depth = 32.0
    scene.world.mist_settings.falloff = "QUADRATIC"

    # Compositor: Atmospheric Blue-Slate Depth Fog + Subtle Cinema Bloom/Glare!
    scene.use_nodes = True
    nt = scene.node_tree
    nt.nodes.clear()
    rl = nt.nodes.new("CompositorNodeRLayers")

    mist_mul = nt.nodes.new("CompositorNodeMath")
    mist_mul.operation = "MULTIPLY"
    mist_mul.inputs[1].default_value = 0.11
    nt.links.new(rl.outputs["Mist"], mist_mul.inputs[0])

    fog_mix = nt.nodes.new("CompositorNodeMixRGB")
    fog_mix.blend_type = "MIX"
    fog_mix.inputs[2].default_value = (0.028, 0.068, 0.125, 1.0)
    nt.links.new(mist_mul.outputs["Value"], fog_mix.inputs["Fac"])
    nt.links.new(rl.outputs["Image"], fog_mix.inputs[1])

    glare = nt.nodes.new("CompositorNodeGlare")
    glare.glare_type = "FOG_GLOW"
    glare.quality = "MEDIUM"
    glare.threshold = 1.45
    glare.size = 7
    glare.mix = -0.32  # gentle tasteful cinema bloom
    comp = nt.nodes.new("CompositorNodeComposite")
    nt.links.new(fog_mix.outputs["Image"], glare.inputs["Image"])
    nt.links.new(glare.outputs["Image"], comp.inputs["Image"])

    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = 15


def build_entire_scene():
    # Clean factory scene
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    tex_dir = os.path.join(ROOT_DIR, "textures")
    tex_paths = generate_all_textures(tex_dir)

    col_world = bpy.data.collections.new("World")
    col_chars = bpy.data.collections.new("Characters")
    col_cams = bpy.data.collections.new("Cameras")
    for col in (col_world, col_chars, col_cams):
        scene.collection.children.link(col)

    # 1. Build Ancient Overgrown Ruin World + VFX
    vfx = build_ruin_world(tex_paths, col_world)

    # 2. Build Bendy Heroes & Skeletons
    jesse = build_mc_hero("Jesse", "jesse", tex_paths, col_chars, has_cape=False)
    petra = build_mc_hero("Petra", "petra", tex_paths, col_chars, has_cape=False)
    steve = build_mc_hero("Steve", "steve", tex_paths, col_chars, has_cape=True)
    skel1 = build_ruin_skeleton("Skeleton1", tex_paths, col_chars)
    skel2 = build_ruin_skeleton("Skeleton2", tex_paths, col_chars)

    # 3. Attach Voxel Weapons & Live Torch
    torch_parts = build_voxel_torch("JesseTorch", col_chars)
    torch_parts[0].parent = jesse["sockets"]["R"]
    torch_parts[0].location = (0.0, 0.05, 0.0)
    torch_parts[0].rotation_euler = (-0.18, 0.0, 0.0)

    petra_sword = build_voxel_sword(
        "PetraSword", col_chars,
        blade_col=(0.82, 0.86, 0.90), edge_col=(0.96, 0.98, 1.0),
        hilt_col=(0.90, 0.70, 0.22), enchanted=False
    )
    petra_sword.parent = petra["sockets"]["R"]
    petra_sword.location = (0.0, 0.06, 0.0)

    steve_sword = build_voxel_sword(
        "SteveDiamondSword", col_chars,
        blade_col=(0.14, 0.84, 0.95), edge_col=(0.45, 0.96, 1.0),
        hilt_col=(0.24, 0.18, 0.34), enchanted=True
    )
    steve_sword.parent = steve["sockets"]["R"]
    steve_sword.location = (0.0, 0.06, 0.0)

    bow1, _, _ = build_voxel_bow("SkelBow1", col_chars)
    bow1.parent = skel1["sockets"]["L"]
    bow1.location = (0.0, 0.06, 0.0)
    bow2, _, _ = build_voxel_bow("SkelBow2", col_chars)
    bow2.parent = skel2["sockets"]["L"]
    bow2.location = (0.0, 0.06, 0.0)

    arrow1 = build_voxel_arrow("Arrow1", col_world, glow=True)
    arrow2 = build_voxel_arrow("Arrow2", col_world, glow=True)

    # 4. Load real 60fps WAV lip-sync curves
    lips_path = os.path.join(ROOT_DIR, "audio", "lipsync.json")
    if os.path.exists(lips_path):
        lips_data = json.load(open(lips_path, encoding="utf-8"))["lips"]
    else:
        lips_data = {c: [0.0] * TOTAL_FRAMES for c in ("jesse", "petra", "steve")}

    # 5. Animate all characters, VFX & multi-camera cinema direction
    animate_jesse(jesse, torch_parts, lips_data["jesse"], step=2)
    animate_petra(petra, petra_sword, lips_data["petra"], step=2)
    animate_steve(steve, steve_sword, lips_data["steve"], step=2)
    animate_skeletons(skel1, skel2, step=2)
    animate_vfx(vfx, arrow1, arrow2, step=2)
    build_and_animate_cameras(scene, col_cams, step=2)
    smooth_all_fcurves()
    return scene


def main():
    args = parse_args()
    scene = build_entire_scene()
    configure_cycles(scene, device_pref=args.device, samples=args.samples)

    if args.save_blend:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_blend)), exist_ok=True)
        bpy.ops.file.pack_all()
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(args.save_blend))
        print(f"[BLEND] Saved packed scene -> {args.save_blend}")

    if args.mode == "build_only":
        return

    os.makedirs(args.outdir, exist_ok=True)
    if args.mode == "preview":
        frames = [int(x.strip()) for x in args.frames.split(",") if x.strip()]
        for fr in frames:
            scene.frame_set(fr)
            # Ensure active marker camera is applied
            active_cam = scene.camera
            for m in sorted(scene.timeline_markers, key=lambda mk: mk.frame):
                if m.frame <= fr and m.camera is not None:
                    active_cam = m.camera
            scene.camera = active_cam
            out_p = os.path.join(args.outdir, f"preview_f{fr:04d}.png")
            scene.render.filepath = out_p
            bpy.ops.render.render(write_still=True)
            print(f"[PREVIEW] Frame {fr:04d} ({active_cam.name}) -> {out_p}")
    elif args.mode == "range":
        s_fr = max(1, args.start)
        e_fr = min(TOTAL_FRAMES, args.end)
        st = max(1, args.step)
        idx = 0
        for fr in range(s_fr, e_fr + 1, st):
            scene.frame_set(fr)
            active_cam = scene.camera
            for m in sorted(scene.timeline_markers, key=lambda mk: mk.frame):
                if m.frame <= fr and m.camera is not None:
                    active_cam = m.camera
            scene.camera = active_cam
            out_p = os.path.join(args.outdir, f"frame_{idx:04d}.png")
            scene.render.filepath = out_p
            bpy.ops.render.render(write_still=True)
            idx += 1
        print(f"[RANGE] Rendered {idx} frames ({s_fr}..{e_fr} step {st}) -> {args.outdir}")


if __name__ == "__main__":
    main()
