"""
Silky 60fps Cinema Choreography, Physics Secondary Motion, Lip-Sync & Multi-Camera Direction
for the 20-second Minecraft 3D Blender Pilot (frames 1..1200 @ 60fps).

Story Timeline (ZERO narration, pure character acting & action):
  0.00 -  4.20s (f   1..252) [CAM_1_WALK]:
    Jesse (torch) & Petra walk cautiously down the moonlit, puddle-strewn ancient ruin corridor.
    Jesse glances over to Petra and speaks (1.15-3.45s): "这里……安静得有点不对劲。"
  4.20 -  7.40s (f 253..444) [CAM_2_OTS_PETRA]:
    Intimate Over-the-Shoulder close-up on Petra (shallow DOF). She scans ahead, draws her sword
    (5.35s) with crisp glint, speaks (4.45-6.98s): "别放松！前面高台上有东西！"
    At 6.55s skeleton bone rattle echoes -> Petra widens eyes & snaps head UP toward the ledge!
  7.40 -  9.20s (f 445..552) [CAM_3_SKELETON]:
    Dramatic low-angle Dutch tilt up at the broken bridge (Y=15, Z=3.0). Two glowing-eyed Ruin
    Skeletons step forward into moonlight, raise curved bows, draw tight, and release Arrow #1 (9.05s)!
  9.20 - 10.80s (f 553..648) [CAM_4_PARRY]:
    Dynamic action mid-shot! Arrow #1 streaks down toward Jesse -> Petra lunges forward & slashes
    upward (9.58s) parrying the arrow in a burst of hot golden sparks (micro camera shake)!
    Arrow #2 launches (10.18s) straight at an off-balance Jesse!
 10.80 - 15.20s (f 649..912) [CAM_5_STEVE_HERO]:
    Steve plummets from the moonlit skylight gap (Y=10.5), cloak billowing!
    Heavy superhero kneel landing at 11.20s (shockwave ring + dust + stone impact camera thump!).
    Draws Enchanted Diamond Sword (11.78s), explodes upward into a sweeping bullet-time 360°
    crescent slash (12.15-13.6s) cleaving Arrow #2 in midair & blasting glowing shockwave up at
    the skeletons -> bone & stone debris + cyan soul sparks rain down! Settles into heroic stance.
 15.20 - 20.00s (f 913..1200) [CAM_6_FINALE]:
    Heroic low-angle close-up on backlit Steve (moonlight rim + cyan diamond glow + warm torch bounce).
    He turns slightly toward Jesse & Petra, gives a calm nod & slight smile, speaks (15.55-18.39s):
    "还好赶上了。跟紧我！" Then all three turn and stride deeper toward the glowing Ancient Portal
    as the camera cranes upward into an epic closing vista.
"""
import json
import math
import random
import bpy
from mathutils import Vector, Euler

FPS = 60
TOTAL_FRAMES = 1200


# ---------------------------------------------------------------------------
# Math & Easing helpers
# ---------------------------------------------------------------------------
def clamp(x, lo=0.0, hi=1.0):
    return lo if x < lo else (hi if x > hi else x)


def smoothstep(t):
    t = clamp(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def smootherstep(t):
    t = clamp(t, 0.0, 1.0)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def lerp(a, b, t):
    return a + (b - a) * t


def vlerp(a, b, t):
    return Vector((lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)))


def seg_t(t, t0, t1, ease=smootherstep):
    if t <= t0:
        return 0.0
    if t >= t1:
        return 1.0
    return ease((t - t0) / (t1 - t0))


def pulse(t, t_center, width):
    u = (t - t_center) / max(width, 1e-5)
    return math.exp(-(u * u))


# ---------------------------------------------------------------------------
# Pose helper
# ---------------------------------------------------------------------------
def set_bone(arm, bname, rot_xyz=(0, 0, 0), loc_xyz=None, frame=1):
    pb = arm.pose.bones[bname]
    pb.rotation_euler = Euler(rot_xyz, "XYZ")
    pb.keyframe_insert(data_path="rotation_euler", frame=frame)
    if loc_xyz is not None:
        pb.location = Vector(loc_xyz)
        pb.keyframe_insert(data_path="location", frame=frame)


def set_face(face, frame, mouth_open=0.0, blink=0.0, eye_xy=(0.0, 0.0),
             brow_l=(0.0, 0.0), brow_r=(0.0, 0.0)):
    """
    face controllers:
      mouth_open: 0..1 (scales Z from 0.16 to 1.15)
      blink: 0..1 (scales eyelid Z from 0.04 to 1.0)
      eye_xy: (-1..1 horizontal, -1..1 vertical) pupil tracking
      brow_l/r: (height_offset_m, tilt_rad_y)
    """
    m = face["mouth"]
    m.scale = (1.0 + mouth_open * 0.12, 1.0, 0.16 + mouth_open * 0.98)
    m.keyframe_insert(data_path="scale", frame=frame)

    for side, sgn in (("L", -1.0), ("R", +1.0)):
        lid = face[f"lid_{side}"]
        lid.scale = (1.0, 1.0, 0.04 + clamp(blink) * 0.96)
        lid.keyframe_insert(data_path="scale", frame=frame)

        eye = face[f"eye_{side}"]
        base_x = sgn * 2.05 * 0.058
        base_y = 4.08 * 0.058
        base_z = 3.75 * 0.058
        eye.location = (
            base_x + eye_xy[0] * 0.022,
            base_y,
            base_z + eye_xy[1] * 0.014,
        )
        eye.keyframe_insert(data_path="location", frame=frame)

        br = face[f"brow_{side}"]
        dh, tilt = brow_l if side == "L" else brow_r
        br.location = (base_x, 4.20 * 0.058, (3.75 + 0.96) * 0.058 + dh)
        br.rotation_euler = (0.0, tilt, 0.0)
        br.keyframe_insert(data_path="location", frame=frame)
        br.keyframe_insert(data_path="rotation_euler", frame=frame)


def natural_blink(t, seed=0.0):
    """Natural periodic double-curve blink every ~3.2s."""
    period = 3.15
    phase = (t + seed) % period
    if phase < 0.16:
        return math.sin(math.pi * (phase / 0.16)) ** 1.4
    return 0.0


def walk_pose_values(phase, amp=1.0):
    """
    Natural bendy Minecraft walk cycle:
    Returns (pelvis_z_bob, pelvis_yaw, chest_yaw, l_thigh, l_shin, r_thigh, r_shin, l_arm, l_fore, r_arm, r_fore).
    Remember downward bone axes:
      thigh rot_x > 0 = forward; shin rot_x < 0 = knee bends backward!
      arm rot_x > 0 = forward; forearm rot_x > 0 = elbow bends forward!
    """
    s = math.sin(phase)
    c = math.cos(phase)
    bob = abs(s) * 0.055 * amp - 0.025 * amp
    p_yaw = s * 0.11 * amp
    c_yaw = -s * 0.14 * amp

    # Asymmetric natural leg swing with knee lift on forward swing
    r_th = s * 0.56 * amp
    r_sh = -max(0.0, math.sin(phase - 0.65)) * 0.72 * amp - 0.08 * amp
    l_th = -s * 0.56 * amp
    l_sh = -max(0.0, math.sin(phase + math.pi - 0.65)) * 0.72 * amp - 0.08 * amp

    # Counter-swinging arms with relaxed bent elbows
    r_ar = -s * 0.42 * amp
    r_fo = 0.22 + max(0.0, -s) * 0.34 * amp
    l_ar = s * 0.42 * amp
    l_fo = 0.22 + max(0.0, s) * 0.34 * amp
    return bob, p_yaw, c_yaw, l_th, l_sh, r_th, r_sh, l_ar, l_fo, r_ar, r_fo


# ---------------------------------------------------------------------------
# Character Evaluators (sampled cleanly every 2 frames for silky Bezier motion)
# ---------------------------------------------------------------------------
def animate_jesse(rig, torch_parts, lips_jesse, step=2):
    arm = rig["armature"]
    face = rig["face"]
    torch_root, torch_light, flame1, flame2 = torch_parts

    for f in range(1, TOTAL_FRAMES + 1, step):
        t = (f - 1) / FPS
        mouth = lips_jesse[min(f - 1, len(lips_jesse) - 1)]

        # World trajectory along corridor (+Y)
        if t < 4.2:
            # Walking from Y=1.2 to Y=6.2
            u = t / 4.2
            pos = Vector((-0.78, lerp(1.2, 6.2, u), 0.0))
            walk_amp = 1.0 - smoothstep((t - 3.6) / 0.6)
            body_yaw = 0.0
        elif t < 9.2:
            # Stopped & alert at Y=6.2
            pos = Vector((-0.78, 6.2, 0.0))
            walk_amp = 0.0
            # Slightly angled toward Petra during dialogue, then snaps forward
            body_yaw = -0.35 * (1.0 - seg_t(t, 6.4, 6.9))
        elif t < 11.4:
            # Startled step back from incoming arrows!
            u = seg_t(t, 9.2, 10.6)
            pos = Vector((-0.78 - 0.25 * u, 6.2 - 0.75 * u, 0.0))
            walk_amp = 0.35 * math.sin(math.pi * u)
            body_yaw = 0.12 * u
        elif t < 17.7:
            # Watches Steve's heroic landing & slash in awe, steps slightly closer
            u = seg_t(t, 14.5, 15.8)
            pos = Vector((-1.03 + 0.15 * u, 5.45 + 1.45 * u, 0.0))
            walk_amp = 0.45 * math.sin(math.pi * u)
            body_yaw = -0.18 * (1.0 - seg_t(t, 17.2, 17.7))
        else:
            # Striding forward with Steve & Petra toward Ancient Portal
            u = (t - 17.7) / 2.3
            pos = Vector((-0.88, lerp(6.9, 10.8, u), 0.0))
            walk_amp = smoothstep((t - 17.7) / 0.35)
            body_yaw = 0.0

        arm.location = pos
        arm.rotation_euler = (0.0, 0.0, body_yaw)
        arm.keyframe_insert(data_path="location", frame=f)
        arm.keyframe_insert(data_path="rotation_euler", frame=f)

        # Walk + breathing + recoil kinematics
        phase = t * 5.2
        bob, p_yaw, c_yaw, l_th, l_sh, r_th, r_sh, l_ar, l_fo, r_ar, r_fo = walk_pose_values(phase, walk_amp)
        breath = math.sin(t * 2.4) * 0.025

        # Shock recoil crouch at 9.2..11.2s
        recoil = seg_t(t, 9.25, 9.65) * (1.0 - seg_t(t, 11.4, 12.6))
        pel_z = bob - recoil * 0.14
        chest_pitch = -0.05 - breath - recoil * 0.18

        # Head look targets:
        # 1.2..4.1s: glances right toward Petra while talking; 6.5..11.0s: looks UP at skeleton ledge;
        # 11.2..17.4s: watches Steve!
        if 1.1 <= t <= 4.1:
            g = seg_t(t, 1.1, 1.55) * (1.0 - seg_t(t, 3.55, 4.05))
            head_yaw = -0.48 * g
            head_pitch = 0.04 * g
            eye_xy = (0.55 * g, 0.0)
        elif 6.5 <= t <= 11.2:
            g = seg_t(t, 6.55, 6.95)
            head_yaw = 0.12 * g
            head_pitch = 0.36 * g  # looks UP toward ledge
            eye_xy = (0.15 * g, 0.65 * g)
        elif 11.2 <= t <= 17.5:
            g = seg_t(t, 11.2, 11.6) * (1.0 - seg_t(t, 17.0, 17.5))
            head_yaw = -0.25 * g
            head_pitch = 0.10 * g
            eye_xy = (0.35 * g, 0.15 * g)
        else:
            head_yaw = math.sin(t * 0.9) * 0.08
            head_pitch = 0.02
            eye_xy = (0.0, 0.0)

        # Right arm ALWAYS holds torch aloft gracefully (bent elbow, raised forward-up!)
        r_arm_x = 0.95 + math.sin(phase) * 0.06 * walk_amp + recoil * 0.38
        r_arm_z = -0.18 - recoil * 0.15
        r_fore_x = 0.68 + math.cos(phase) * 0.05 * walk_amp + recoil * 0.25

        # Left arm guards defensively during arrow recoil
        l_arm_x = l_ar + recoil * 1.15
        l_arm_z = 0.08 + recoil * 0.32
        l_fore_x = l_fo + recoil * 0.95

        set_bone(arm, "pelvis", (0.0, p_yaw, 0.0), (0.0, 0.0, pel_z), f)
        set_bone(arm, "chest", (chest_pitch, c_yaw - recoil * 0.22, 0.0), None, f)
        set_bone(arm, "head", (head_pitch, head_yaw, 0.0), None, f)
        set_bone(arm, "upper_arm_R", (r_arm_x, 0.0, r_arm_z), None, f)
        set_bone(arm, "forearm_R", (r_fore_x, 0.0, 0.0), None, f)
        set_bone(arm, "hand_R", (-0.35, 0.0, 0.0), None, f)
        set_bone(arm, "upper_arm_L", (l_arm_x, 0.0, l_arm_z), None, f)
        set_bone(arm, "forearm_L", (l_fore_x, 0.0, 0.0), None, f)
        set_bone(arm, "thigh_R", (r_th + recoil * 0.35, 0.0, 0.0), None, f)
        set_bone(arm, "shin_R", (r_sh - recoil * 0.45, 0.0, 0.0), None, f)
        set_bone(arm, "thigh_L", (l_th - recoil * 0.15, 0.0, 0.0), None, f)
        set_bone(arm, "shin_L", (l_sh - recoil * 0.28, 0.0, 0.0), None, f)

        # Expressive brows (worried in walk, shocked in ambush, relieved at end)
        if recoil > 0.2:
            brow_l = (0.016, -0.18)
            brow_r = (0.016, +0.18)
        elif t < 7.0:
            brow_l = (0.004, +0.12)
            brow_r = (0.004, -0.12)
        else:
            brow_l = (0.006, 0.0)
            brow_r = (0.006, 0.0)

        set_face(face, f, mouth_open=mouth, blink=natural_blink(t, 0.4),
                 eye_xy=eye_xy, brow_l=brow_l, brow_r=brow_r)

        # Live flickering torch flame & warm energy pulse!
        flick = 1.0 + 0.14 * math.sin(t * 17.3) + 0.09 * math.sin(t * 29.1) + 0.05 * math.cos(t * 43.0)
        torch_light.data.energy = 128.0 * flick
        torch_light.data.keyframe_insert(data_path="energy", frame=f)
        flame1.scale = (1.0, 1.0, 0.88 + 0.24 * flick)
        flame2.scale = (0.9 + 0.15 * flick, 0.9 + 0.15 * flick, 0.8 + 0.35 * flick)
        flame1.keyframe_insert(data_path="scale", frame=f)
        flame2.keyframe_insert(data_path="scale", frame=f)


def animate_petra(rig, sword_obj, lips_petra, step=2):
    arm = rig["armature"]
    face = rig["face"]

    for f in range(1, TOTAL_FRAMES + 1, step):
        t = (f - 1) / FPS
        mouth = lips_petra[min(f - 1, len(lips_petra) - 1)]

        # Position & facing
        if t < 4.2:
            u = t / 4.2
            pos = Vector((0.86, lerp(0.65, 5.75, u), 0.0))
            walk_amp = 1.0 - smoothstep((t - 3.6) / 0.6)
            body_yaw = 0.0
        elif t < 9.15:
            pos = Vector((0.86, 5.75, 0.0))
            walk_amp = 0.0
            # Faces slightly toward Jesse during OTS dialogue, then pivots toward ledge
            body_yaw = 0.42 * (1.0 - seg_t(t, 6.45, 6.95))
        elif t < 10.6:
            # Heroic lunge forward to parry Arrow #1 protecting Jesse!
            u = seg_t(t, 9.18, 9.58)
            pos = Vector((lerp(0.86, 0.18, u), lerp(5.75, 6.75, u), 0.0))
            walk_amp = 0.6 * math.sin(math.pi * u)
            body_yaw = 0.25 * u
        elif t < 17.7:
            # Steps aside as Steve drops in front, watches in respect
            u = seg_t(t, 11.0, 12.0)
            pos = Vector((lerp(0.18, 0.96, u), lerp(6.75, 6.85, u), 0.0))
            walk_amp = 0.35 * math.sin(math.pi * u)
            body_yaw = 0.22 * (1.0 - seg_t(t, 17.2, 17.7))
        else:
            u = (t - 17.7) / 2.3
            pos = Vector((0.96, lerp(6.85, 10.75, u), 0.0))
            walk_amp = smoothstep((t - 17.7) / 0.35)
            body_yaw = 0.0

        arm.location = pos
        arm.rotation_euler = (0.0, 0.0, body_yaw)
        arm.keyframe_insert(data_path="location", frame=f)
        arm.keyframe_insert(data_path="rotation_euler", frame=f)

        phase = t * 5.2 + 0.9
        bob, p_yaw, c_yaw, l_th, l_sh, r_th, r_sh, l_ar, l_fo, r_ar, r_fo = walk_pose_values(phase, walk_amp)
        breath = math.sin(t * 2.6 + 1.0) * 0.022

        # Sword draw at 5.35s & upward parry slash at 9.58s!
        drawn = seg_t(t, 5.20, 5.75)
        draw_pull = pulse(t, 5.38, 0.18)
        parry_wind = pulse(t, 9.32, 0.16)
        parry_hit = pulse(t, 9.58, 0.14)
        parry_follow = seg_t(t, 9.58, 9.85) * (1.0 - seg_t(t, 10.4, 11.2))

        # Show sword in hand once drawn (scale cleanly from hip draw)
        sw_vis = seg_t(t, 5.18, 5.36)
        sword_obj.scale = (sw_vis, sw_vis, sw_vis)
        sword_obj.keyframe_insert(data_path="scale", frame=f)

        # Right arm choreography: walk -> reach hip & draw -> combat ready -> parry slash!
        if drawn < 0.01:
            r_ax, r_az, r_fx = r_ar, -0.06, r_fo
        else:
            # Combat ready pose
            base_ax = 0.72
            base_az = -0.22
            base_fx = 0.52
            r_ax = lerp(r_ar, base_ax, drawn) - draw_pull * 0.65 - parry_wind * 0.55 + parry_hit * 1.15 + parry_follow * 0.55
            r_az = lerp(-0.06, base_az, drawn) + draw_pull * 0.55 - parry_wind * 0.45 + parry_hit * 0.85
            r_fx = lerp(r_fo, base_fx, drawn) + draw_pull * 0.60 + parry_wind * 0.45 - parry_hit * 0.25

        # Torso anticipation & parry twist
        pel_z = bob - (parry_wind * 0.10 + parry_hit * 0.06)
        ch_yaw = c_yaw + parry_wind * 0.42 - parry_hit * 0.62 - parry_follow * 0.22
        ch_pitch = -0.04 - breath - parry_hit * 0.18

        # Expressive head & eye acting!
        if 4.2 <= t < 6.55:
            # Looks at Jesse while warning him, glancing once forward
            look_fwd = pulse(t, 5.85, 0.45)
            h_yaw = lerp(0.32, -0.08, look_fwd)
            h_pitch = lerp(0.02, 0.12, look_fwd)
            eye_xy = (-0.45 * (1 - look_fwd), 0.1 * look_fwd)
        elif 6.55 <= t < 11.0:
            # Snaps head UP sharply toward skeleton ledge on bone rattle!
            g = seg_t(t, 6.55, 6.82)
            h_yaw = -0.08 * g
            h_pitch = 0.42 * g
            eye_xy = (0.0, 0.72 * g)
        elif 11.0 <= t < 17.5:
            g = seg_t(t, 11.0, 11.4) * (1.0 - seg_t(t, 17.0, 17.5))
            h_yaw = 0.34 * g
            h_pitch = 0.08 * g
            eye_xy = (-0.38 * g, 0.12 * g)
        else:
            h_yaw = -0.06
            h_pitch = 0.02
            eye_xy = (0.0, 0.0)

        set_bone(arm, "pelvis", (0.0, p_yaw, 0.0), (0.0, 0.0, pel_z), f)
        set_bone(arm, "chest", (ch_pitch, ch_yaw, 0.0), None, f)
        set_bone(arm, "head", (h_pitch, h_yaw, 0.0), None, f)
        set_bone(arm, "upper_arm_R", (r_ax, 0.0, r_az), None, f)
        set_bone(arm, "forearm_R", (r_fx, 0.0, 0.0), None, f)
        set_bone(arm, "hand_R", (0.28 + parry_hit * 0.45, 0.0, 0.0), None, f)
        set_bone(arm, "upper_arm_L", (l_ar + drawn * 0.35 + parry_hit * 0.45, 0.0, 0.12 + parry_hit * 0.35), None, f)
        set_bone(arm, "forearm_L", (l_fo + drawn * 0.40, 0.0, 0.0), None, f)
        set_bone(arm, "thigh_R", (r_th + parry_hit * 0.48, 0.0, 0.0), None, f)
        set_bone(arm, "shin_R", (r_sh - parry_hit * 0.45, 0.0, 0.0), None, f)
        set_bone(arm, "thigh_L", (l_th - parry_hit * 0.35, 0.0, 0.0), None, f)
        set_bone(arm, "shin_L", (l_sh - parry_hit * 0.25, 0.0, 0.0), None, f)

        # Animated trailing crimson scarf tail (secondary wind/walk follow-through!)
        sway = math.sin(t * 5.2 - 0.8) * (0.14 * walk_amp + 0.05) + parry_hit * 0.48
        set_bone(arm, "scarf_1", (-0.15 - parry_hit * 0.35, 0.0, sway), None, f)
        set_bone(arm, "scarf_2", (-0.10 - parry_hit * 0.25, 0.0, math.sin(t * 5.2 - 1.5) * 0.22), None, f)

        # Fierce focused brows during warning & parry
        alert = seg_t(t, 4.3, 4.6) * (1.0 - seg_t(t, 14.5, 15.5))
        shock = pulse(t, 6.72, 0.22)
        bl = (-0.008 * alert + 0.022 * shock, -0.22 * alert + 0.18 * shock)
        br = (-0.008 * alert + 0.022 * shock, +0.22 * alert - 0.18 * shock)
        set_face(face, f, mouth_open=mouth, blink=natural_blink(t, 1.7),
                 eye_xy=eye_xy, brow_l=bl, brow_r=br)


def animate_steve(rig, sword_obj, lips_steve, step=2):
    arm = rig["armature"]
    face = rig["face"]

    for f in range(1, TOTAL_FRAMES + 1, step):
        t = (f - 1) / FPS
        mouth = lips_steve[min(f - 1, len(lips_steve) - 1)]

        # Steve stays above the broken skylight until 10.65s, then plummets in!
        if t < 10.65:
            pos = Vector((0.0, 9.6, 11.5))
            body_yaw = 0.0
            walk_amp = 0.0
            in_air = 1.0
            land_crouch = 0.0
            slash_u = 0.0
        elif t < 11.20:
            # Accelerating gravity drop from Z=9.2 -> Z=0.0 at Y=9.4!
            u = (t - 10.65) / 0.55
            pos = Vector((0.0, lerp(9.8, 9.2, u), lerp(9.2, 0.0, u * u)))
            body_yaw = 0.0
            walk_amp = 0.0
            in_air = 1.0 - u * 0.3
            land_crouch = 0.0
            slash_u = 0.0
        elif t < 12.05:
            # Heavy Superhero Landing kneel -> explosive coiled rise!
            pos = Vector((0.0, 9.2, 0.0))
            in_air = 0.0
            # Deep squash at 11.20..11.45, then rises smoothly to 12.05
            land_crouch = (1.0 - seg_t(t, 11.42, 12.02))
            body_yaw = -0.35 * seg_t(t, 11.65, 12.05)  # coils right for massive slash!
            walk_amp = 0.0
            slash_u = 0.0
        elif t < 13.85:
            # Explosive leap + 360° Bullet-Time Enchanted Diamond Sword Slash!
            u = (t - 12.05) / 1.80
            # Slight cinematic slow-motion hang near apex (t=12.45..13.15)
            arc_z = math.sin(math.pi * clamp(u / 0.85, 0.0, 1.0)) * 0.92
            pos = Vector((0.0, lerp(9.2, 10.4, smootherstep(u)), arc_z))
            in_air = arc_z
            land_crouch = pulse(t, 13.65, 0.16) * 0.55
            # Sweeping heroic spin slash: coils from -0.35 rad through +2.2 rad back to 0!
            slash_u = seg_t(t, 12.10, 13.05, ease=smoothstep)
            body_yaw = lerp(-0.45, 2.0 * math.pi, slash_u)
            walk_amp = 0.0
        elif t < 17.70:
            # Heroic turn to look back at Jesse & Petra (faces roughly -Y/+X toward camera & friends!)
            pos = Vector((0.0, 10.4, 0.0))
            in_air = 0.0
            land_crouch = 0.0
            slash_u = 0.0
            # Turns 140° to face back toward camera/friends for heroic close-up, then turns back +Y at 17.3s
            turn_back = seg_t(t, 14.3, 15.15) * (1.0 - seg_t(t, 17.15, 17.75))
            body_yaw = turn_back * 2.55
            walk_amp = 0.0
        else:
            # Confident heroic stride into the ruin toward the glowing Ancient Portal!
            u = (t - 17.70) / 2.30
            pos = Vector((0.0, lerp(10.4, 14.2, u), 0.0))
            body_yaw = 0.0
            walk_amp = smoothstep((t - 17.70) / 0.35)
            in_air = 0.0
            land_crouch = 0.0
            slash_u = 0.0

        arm.location = pos
        arm.rotation_euler = (0.0, 0.0, body_yaw)
        arm.keyframe_insert(data_path="location", frame=f)
        arm.keyframe_insert(data_path="rotation_euler", frame=f)

        # Enchanted sword drawn cleanly at 11.65s
        sw_s = seg_t(t, 11.55, 11.82)
        sword_obj.scale = (sw_s, sw_s, sw_s)
        sword_obj.keyframe_insert(data_path="scale", frame=f)

        # Body kinematics
        phase = t * 5.0
        bob, p_yaw, c_yaw, l_th, l_sh, r_th, r_sh, l_ar, l_fo, r_ar, r_fo = walk_pose_values(phase, walk_amp)
        breath = math.sin(t * 2.2) * 0.02

        slash_peak = pulse(t, 12.55, 0.36)
        pel_z = bob - land_crouch * 0.42
        ch_pitch = -0.04 - breath - land_crouch * 0.48 - slash_peak * 0.25
        ch_yaw = c_yaw + slash_peak * 0.55

        # Limbs: dive pose -> superhero 3-point kneel -> full-extension diamond slash -> heroic stance -> walk
        dive = 1.0 if (10.65 <= t < 11.20) else 0.0
        if dive > 0.5:
            r_ax, r_az, r_fx = -0.55, -0.55, 0.55
            l_ax, l_az, l_fx = 0.45, 0.45, 0.65
            r_th_v, r_sh_v = 0.72, -1.15
            l_th_v, l_sh_v = -0.25, -0.55
        elif land_crouch > 0.05 and t < 12.1:
            # Iconic 3-point superhero landing: right knee forward, left knee down, left fist touching floor!
            c = land_crouch
            r_ax, r_az, r_fx = lerp(0.55, -0.65, c), -0.35 * c - 0.15, lerp(0.35, 0.55, c)
            l_ax, l_az, l_fx = lerp(0.15, 1.35, c), 0.25 * c, lerp(0.25, 0.15, c)
            r_th_v, r_sh_v = 1.15 * c, -1.35 * c
            l_th_v, l_sh_v = -0.25 * c, -1.45 * c
        elif 12.05 <= t < 13.85:
            # Full dynamic horizontal-diagonal enchanted diamond sword slash!
            r_ax = lerp(0.45, 1.48, slash_peak)
            r_az = lerp(-0.25, -1.05, slash_peak)
            r_fx = lerp(0.35, 0.18, slash_peak)
            l_ax = 0.55 * slash_peak
            l_az = 0.45 * slash_peak + 0.12
            l_fx = 0.75 * slash_peak + 0.20
            r_th_v = 0.45 * slash_peak
            r_sh_v = -0.65 * slash_peak
            l_th_v = -0.35 * slash_peak
            l_sh_v = -0.55 * slash_peak
        else:
            # Calm heroic sword-at-ready pose / confident stride
            r_ax = r_ar * 0.45 + 0.36
            r_az = -0.18
            r_fx = 0.34
            l_ax = l_ar
            l_az = 0.10
            l_fx = l_fo
            r_th_v, r_sh_v = r_th, r_sh
            l_th_v, l_sh_v = l_th, l_sh

        # Head & Eyes: fierce focus during drop/slash, warm reassuring look at Jesse & Petra in finale!
        if 14.8 <= t <= 17.3:
            h_yaw = 0.18 * seg_t(t, 14.8, 15.3)
            h_pitch = 0.04 + pulse(t, 16.3, 0.25) * -0.10  # calm reassuring nod!
            eye_xy = (-0.18, 0.0)
        elif land_crouch > 0.1:
            h_yaw = 0.0
            h_pitch = 0.42 * land_crouch  # looks up fiercely from superhero kneel!
            eye_xy = (0.0, 0.35 * land_crouch)
        else:
            h_yaw = 0.0
            h_pitch = 0.03
            eye_xy = (0.0, 0.0)

        set_bone(arm, "pelvis", (0.0, p_yaw, 0.0), (0.0, 0.0, pel_z), f)
        set_bone(arm, "chest", (ch_pitch, ch_yaw, 0.0), None, f)
        set_bone(arm, "head", (h_pitch, h_yaw, 0.0), None, f)
        set_bone(arm, "upper_arm_R", (r_ax, 0.0, r_az), None, f)
        set_bone(arm, "forearm_R", (r_fx, 0.0, 0.0), None, f)
        set_bone(arm, "hand_R", (0.32 + slash_peak * 0.35, 0.0, 0.0), None, f)
        set_bone(arm, "upper_arm_L", (l_ax, 0.0, l_az), None, f)
        set_bone(arm, "forearm_L", (l_fx, 0.0, 0.0), None, f)
        set_bone(arm, "thigh_R", (r_th_v, 0.0, 0.0), None, f)
        set_bone(arm, "shin_R", (r_sh_v, 0.0, 0.0), None, f)
        set_bone(arm, "thigh_L", (l_th_v, 0.0, 0.0), None, f)
        set_bone(arm, "shin_L", (l_sh_v, 0.0, 0.0), None, f)

        # Dynamic 3-bone billowing cloak physics (lifts wildly in fall & spin, settles gently!)
        billow = dive * 1.15 + slash_peak * 0.95 + land_crouch * 0.45 + walk_amp * 0.25 + 0.08
        wave1 = math.sin(t * 7.5) * (0.12 + billow * 0.14)
        wave2 = math.sin(t * 7.5 - 0.9) * (0.14 + billow * 0.18)
        wave3 = math.sin(t * 7.5 - 1.8) * (0.16 + billow * 0.22)
        set_bone(arm, "cape_1", (-billow * 0.65 + wave1 * 0.4, 0.0, wave1 * 0.35), None, f)
        set_bone(arm, "cape_2", (-billow * 0.42 + wave2 * 0.5, 0.0, wave2 * 0.45), None, f)
        set_bone(arm, "cape_3", (-billow * 0.28 + wave3 * 0.6, 0.0, wave3 * 0.55), None, f)

        # Heroic focused brows -> relaxed warm smile in finale
        fierce = 1.0 - seg_t(t, 14.2, 15.0)
        bl = (-0.008 * fierce + 0.004 * (1 - fierce), -0.20 * fierce)
        br = (-0.008 * fierce + 0.004 * (1 - fierce), +0.20 * fierce)
        set_face(face, f, mouth_open=mouth, blink=natural_blink(t, 2.3),
                 eye_xy=eye_xy, brow_l=bl, brow_r=br)


def animate_skeletons(skel1, skel2, step=2):
    """Two Ruin Skeleton archers emerging on the bridge (Y=14.6, Z=3.02), aiming down & shattering at 12.65s."""
    configs = [
        (skel1, -0.95, 14.55, 6.75, 9.05),
        (skel2, +1.05, 14.75, 7.10, 10.18),
    ]
    for sk, sx, sy, t_step, t_fire in configs:
        arm = sk["armature"]
        for f in range(1, TOTAL_FRAMES + 1, step):
            t = (f - 1) / FPS
            # Shattered & blown away by Steve's diamond sword shockwave at t=12.68s!
            if t >= 12.70:
                arm.location = (sx, sy, -40.0)
                arm.keyframe_insert(data_path="location", frame=f)
                continue

            # Step forward from shadow (Y+1.6) to bridge edge (sy), facing -Y (yaw = pi)
            u = seg_t(t, t_step, t_step + 1.1)
            pos = Vector((sx, lerp(sy + 1.8, sy, u), 3.02))
            knock = seg_t(t, 12.50, 12.68)
            pos.y += knock * 1.4
            pos.z += knock * 0.8
            arm.location = pos
            arm.rotation_euler = (knock * 0.6, 0.0, math.pi + (0.14 if sx < 0 else -0.14))
            arm.keyframe_insert(data_path="location", frame=f)
            arm.keyframe_insert(data_path="rotation_euler", frame=f)

            draw = seg_t(t, t_step + 0.8, t_fire - 0.1) * (1.0 - seg_t(t, t_fire, t_fire + 0.25))
            # Left arm extends bow forward aiming down (-0.28 pitch), right arm draws bowstring back!
            set_bone(arm, "pelvis", (0.0, 0.0, 0.0), (0.0, 0.0, math.sin(t * 4.0) * 0.02), f)
            set_bone(arm, "chest", (-0.18 * draw, -0.35 * draw, 0.0), None, f)
            set_bone(arm, "head", (-0.28, 0.15 * draw, 0.0), None, f)
            set_bone(arm, "upper_arm_L", (1.35, 0.0, 0.15), None, f)
            set_bone(arm, "forearm_L", (0.15, 0.0, 0.0), None, f)
            set_bone(arm, "upper_arm_R", (1.28 - draw * 0.35, 0.0, -0.35), None, f)
            set_bone(arm, "forearm_R", (0.45 + draw * 1.15, 0.0, 0.0), None, f)
            w_amp = math.sin(math.pi * u) * 0.8
            set_bone(arm, "thigh_R", (math.sin(t * 6.0) * 0.45 * w_amp, 0.0, 0.0), None, f)
            set_bone(arm, "shin_R", (-0.18, 0.0, 0.0), None, f)
            set_bone(arm, "thigh_L", (-math.sin(t * 6.0) * 0.45 * w_amp, 0.0, 0.0), None, f)
            set_bone(arm, "shin_L", (-0.18, 0.0, 0.0), None, f)


# ---------------------------------------------------------------------------
# Dynamic Arrows & Combat VFX Animation
# ---------------------------------------------------------------------------
def animate_vfx(vfx, arrow1, arrow2, step=2):
    rng = random.Random(9001)

    # Pre-generate deterministic particle launch velocities
    parry_vel = [(rng.uniform(-2.8, 2.8), rng.uniform(-2.2, 2.5), rng.uniform(0.8, 4.2)) for _ in vfx["parry_sparks"]]
    slash_vel = [(rng.uniform(-4.5, 4.5), rng.uniform(-2.5, 5.5), rng.uniform(0.6, 5.0)) for _ in vfx["slash_sparks"]]
    stone_vel = [(rng.uniform(-3.8, 3.8), rng.uniform(0.5, 4.2), rng.uniform(1.5, 5.5)) for _ in vfx["stone_debris"]]
    bone_vel = [(rng.uniform(-3.5, 3.5), rng.uniform(0.2, 4.8), rng.uniform(1.8, 5.8)) for _ in vfx["bone_debris"]]
    dust_base = [Vector(o.location) for o in vfx["dust"]]

    slash_arc = vfx["slash_arc"]
    slash_mix = vfx["slash_mix"]
    shock_ring = vfx["shock_ring"]

    for f in range(1, TOTAL_FRAMES + 1, step):
        t = (f - 1) / FPS

        # 1. Floating Dust Motes (gentle slow upward drift through moonlight)
        for i, do in enumerate(vfx["dust"]):
            b = dust_base[i]
            do.location = (
                b.x + math.sin(t * 0.55 + i) * 0.22,
                b.y + math.cos(t * 0.42 + i * 1.3) * 0.18,
                b.z + ((t * 0.12 + i * 0.37) % 1.4) - 0.7,
            )
            do.keyframe_insert(data_path="location", frame=f)

        # 2. Arrow #1: fired at 9.05s from Skeleton 1 (-0.95, 14.3, 4.2) -> parried by Petra at 9.58s (0.2, 7.1, 1.35) -> deflects into right pillar!
        if 9.02 <= t < 9.58:
            u = (t - 9.02) / 0.56
            p = vlerp((-0.95, 14.3, 4.25), (0.22, 7.05, 1.35), u)
            d = Vector((0.22 - (-0.95), 7.05 - 14.3, 1.35 - 4.25)).normalized()
            arrow1.location = p
            arrow1.rotation_euler = d.to_track_quat("Y", "Z").to_euler()
        elif 9.58 <= t < 11.5:
            u = clamp((t - 9.58) / 0.38, 0.0, 1.0)
            p = vlerp((0.22, 7.05, 1.35), (3.42, 6.2, 2.35), u)
            arrow1.location = p
            arrow1.rotation_euler = (0.3, u * 6.5, -1.2)
        else:
            arrow1.location = (0, 0, -50)
        arrow1.keyframe_insert(data_path="location", frame=f)
        arrow1.keyframe_insert(data_path="rotation_euler", frame=f)

        # 3. Arrow #2: fired at 10.18s from Skeleton 2 (+1.05, 14.5, 4.25) -> streaks down -> CLEAVED by Steve at 12.50s (0.0, 10.0, 1.55)!
        if 10.18 <= t < 12.50:
            # Slightly stylized dramatic flight (enters frame fast, slows during Steve's bullet-time!)
            u = clamp((t - 10.18) / 2.32, 0.0, 1.0)
            p = vlerp((1.05, 14.5, 4.25), (0.0, 10.1, 1.60), u)
            d = Vector((-1.05, -4.4, -2.65)).normalized()
            arrow2.location = p
            arrow2.rotation_euler = d.to_track_quat("Y", "Z").to_euler()
        else:
            arrow2.location = (0, 0, -50)
        arrow2.keyframe_insert(data_path="location", frame=f)
        arrow2.keyframe_insert(data_path="rotation_euler", frame=f)

        # 4. Landing Shockwave Ring under Steve at t = 11.20 .. 11.95s
        if 11.20 <= t <= 11.95:
            u = (t - 11.20) / 0.75
            s = lerp(0.35, 3.6, smoothstep(u))
            shock_ring.location = (0.0, 9.2, 0.04)
            shock_ring.scale = (s, s, lerp(1.4, 0.05, u))
        else:
            shock_ring.location = (0, 0, -50)
        shock_ring.keyframe_insert(data_path="location", frame=f)
        shock_ring.keyframe_insert(data_path="scale", frame=f)

        # 5. Steve's Glowing Enchanted Diamond Crescent Slash Ribbon (12.22 .. 13.30s)
        if 12.22 <= t <= 13.30:
            u = (t - 12.22) / 1.08
            slash_arc.location = (0.0, 9.95, 1.55)
            slash_arc.rotation_euler = (0.38, -0.25, lerp(-1.2, 2.8, smoothstep(u)))
            sc = lerp(0.65, 1.45, smoothstep(u))
            slash_arc.scale = (sc, sc, sc)
            fade = math.sin(math.pi * u) ** 0.65
            slash_mix.default_value = 0.88 * fade
        else:
            slash_arc.location = (0, 0, -50)
            slash_mix.default_value = 0.0
        slash_arc.keyframe_insert(data_path="location", frame=f)
        slash_arc.keyframe_insert(data_path="rotation_euler", frame=f)
        slash_arc.keyframe_insert(data_path="scale", frame=f)
        slash_mix.keyframe_insert(data_path="default_value", frame=f)

        # 6. Parry Sparks Burst at (0.22, 7.05, 1.35) starting t=9.58s
        if 9.58 <= t <= 10.65:
            dt = t - 9.58
            sc = max(0.01, 1.0 - dt / 1.05)
            for po, (vx, vy, vz) in zip(vfx["parry_sparks"], parry_vel):
                po.location = (0.22 + vx * dt, 7.05 + vy * dt, max(0.03, 1.35 + vz * dt - 4.9 * dt * dt))
                po.scale = (sc, sc, sc)
                po.keyframe_insert(data_path="location", frame=f)
                po.keyframe_insert(data_path="scale", frame=f)
        else:
            for po in vfx["parry_sparks"]:
                po.location = (0, 0, -50)
                po.keyframe_insert(data_path="location", frame=f)

        # 7. Slash Soul Sparks + Shattering Stone & Skeleton Bone Debris starting t=12.52s
        if 12.52 <= t <= 14.80:
            dt = t - 12.52
            sc = max(0.01, 1.0 - dt / 2.2)
            for po, (vx, vy, vz) in zip(vfx["slash_sparks"], slash_vel):
                # Soul sparks float gently upward!
                po.location = (0.0 + vx * dt * 0.7, 10.5 + vy * dt * 0.8, 1.6 + vz * dt * 0.55)
                po.scale = (sc, sc, sc)
                po.keyframe_insert(data_path="location", frame=f)
                po.keyframe_insert(data_path="scale", frame=f)
            for po, (vx, vy, vz) in zip(vfx["stone_debris"], stone_vel):
                po.location = (vx * dt * 0.7, 13.8 + vy * dt * 0.5, max(0.10, 3.2 + vz * dt - 4.9 * dt * dt))
                po.rotation_euler = (dt * vx * 2.5, dt * vz * 2.0, dt * vy * 2.2)
                po.keyframe_insert(data_path="location", frame=f)
                po.keyframe_insert(data_path="rotation_euler", frame=f)
            for po, (vx, vy, vz) in zip(vfx["bone_debris"], bone_vel):
                po.location = (vx * dt * 0.85, 14.4 + vy * dt * 0.65, max(0.08, 3.8 + vz * dt - 4.9 * dt * dt))
                po.rotation_euler = (dt * 4.5, dt * 3.2, dt * 5.1)
                po.keyframe_insert(data_path="location", frame=f)
                po.keyframe_insert(data_path="rotation_euler", frame=f)
        else:
            for pool in (vfx["slash_sparks"], vfx["stone_debris"], vfx["bone_debris"]):
                for po in pool:
                    po.location = (0, 0, -50)
                    po.keyframe_insert(data_path="location", frame=f)


# ---------------------------------------------------------------------------
# Multi-Camera Cinema Direction (6 dedicated cameras switched via markers!)
# ---------------------------------------------------------------------------
def _make_cam(name, collection, lens=38.0, fstop=2.4):
    cd = bpy.data.cameras.new(name)
    cd.lens = lens
    cd.clip_start = 0.1
    cd.clip_end = 120.0
    cd.dof.use_dof = True
    cd.dof.aperture_fstop = fstop
    co = bpy.data.objects.new(name, cd)
    co.rotation_mode = "QUATERNION"
    collection.objects.link(co)
    return co


_CAM_PREV_QUAT = {}


def _aim_cam(cam, pos, target, roll=0.0, frame=1, focus_bias=0.0):
    cam.location = Vector(pos)
    d = Vector(target) - Vector(pos)
    dist = d.length
    quat = d.to_track_quat("-Z", "Y")
    if abs(roll) > 1e-5:
        quat = quat @ Euler((0.0, 0.0, roll), "XYZ").to_quaternion()
    prev = _CAM_PREV_QUAT.get(cam.name)
    if prev is not None and prev.dot(quat) < 0.0:
        quat = -quat
    _CAM_PREV_QUAT[cam.name] = quat.copy()
    cam.rotation_quaternion = quat
    cam.data.dof.focus_distance = max(0.5, dist + focus_bias)
    cam.keyframe_insert(data_path="location", frame=frame)
    cam.keyframe_insert(data_path="rotation_quaternion", frame=frame)
    cam.data.dof.keyframe_insert(data_path="focus_distance", frame=frame)


def build_and_animate_cameras(scene, collection, step=2):
    c1 = _make_cam("CAM_1_WALK", collection, lens=35.0, fstop=2.8)
    c2 = _make_cam("CAM_2_OTS_PETRA", collection, lens=55.0, fstop=2.0)
    c3 = _make_cam("CAM_3_SKELETON", collection, lens=42.0, fstop=2.8)
    c4 = _make_cam("CAM_4_PARRY", collection, lens=32.0, fstop=3.2)
    c5 = _make_cam("CAM_5_STEVE_HERO", collection, lens=34.0, fstop=2.8)
    c6 = _make_cam("CAM_6_FINALE", collection, lens=45.0, fstop=2.2)

    # Timeline Camera Markers (clean cinema cuts!)
    cuts = [
        (1, c1),
        (253, c2),
        (445, c3),
        (553, c4),
        (649, c5),
        (913, c6),
    ]
    scene.timeline_markers.clear()
    for cf, co in cuts:
        m = scene.timeline_markers.new(co.name, frame=cf)
        m.camera = co
    scene.camera = c1

    for f in range(1, TOTAL_FRAMES + 1, step):
        t = (f - 1) / FPS

        # CAM 1 (0.0 - 4.2s): Low Steadicam tracking ahead of Jesse & Petra walking through puddles & moonlight
        if f <= 260:
            u = clamp(t / 4.2)
            sway_x = math.sin(t * 2.1) * 0.05
            sway_z = math.cos(t * 2.6) * 0.03
            pos = (lerp(-0.15, 0.35, u) + sway_x, lerp(4.6, 9.2, u), lerp(1.18, 1.38, u) + sway_z)
            tgt = (lerp(-0.15, 0.0, u), lerp(1.1, 6.0, u), 1.38)
            _aim_cam(c1, pos, tgt, frame=f)

        # CAM 2 (4.2 - 7.4s): Intimate Over-the-Shoulder close-up past Jesse's torch onto Petra's face!
        if 245 <= f <= 452:
            u = clamp((t - 4.2) / 3.2)
            snap_up = seg_t(t, 6.55, 7.15)
            pos = (lerp(-0.68, -0.52, u), lerp(7.05, 7.30, u), lerp(1.54, 1.58, u) - snap_up * 0.10)
            tgt = (0.78, 5.75, 1.52 + snap_up * 0.14)
            _aim_cam(c2, pos, tgt, roll=snap_up * 0.05, frame=f)

        # CAM 3 (7.4 - 9.2s): Dramatic low-angle Dutch tilt up at Skeletons on moonlit bridge!
        if 438 <= f <= 560:
            u = clamp((t - 7.4) / 1.8)
            pos = (lerp(-1.6, 0.8, u), lerp(9.8, 10.6, u), lerp(1.35, 1.65, u))
            tgt = (0.0, 14.6, 4.15)
            _aim_cam(c3, pos, tgt, roll=-0.09 + u * 0.04, frame=f)

        # CAM 4 (9.2 - 10.8s): High-energy parry shot with crisp impact camera shake at t=9.58s!
        if 545 <= f <= 656:
            u = clamp((t - 9.2) / 1.6)
            sh = pulse(t, 9.58, 0.12)
            shake = Vector((math.sin(t * 95) * 0.11 * sh, 0.0, math.cos(t * 112) * 0.09 * sh))
            pos = Vector((lerp(2.45, 2.05, u), lerp(8.9, 9.6, u), lerp(1.42, 1.55, u))) + shake
            tgt = Vector((lerp(-0.1, -0.35, u), lerp(6.6, 6.4, u), 1.38))
            _aim_cam(c4, pos, tgt, roll=0.05 * sh, frame=f)

        # CAM 5 (10.8 - 15.2s): Steve skylight drop -> landing thump -> sweeping bullet-time orbit slash!
        if 640 <= f <= 920:
            thump = pulse(t, 11.22, 0.14)
            sh_slash = pulse(t, 12.55, 0.16)
            shake = Vector((
                math.sin(t * 88) * (0.14 * thump + 0.10 * sh_slash),
                0.0,
                math.cos(t * 105) * (0.16 * thump + 0.08 * sh_slash),
            ))
            if t < 11.85:
                # Follow Steve dropping down from skylight to ground landing!
                u = clamp((t - 10.8) / 1.05)
                pos = Vector((lerp(-2.5, -2.2, u), lerp(6.2, 6.4, u), lerp(1.6, 0.95, smootherstep(u)))) + shake
                steve_z = lerp(6.5, 1.05, smootherstep(clamp((t - 10.8) / 0.45)))
                tgt = Vector((0.0, 9.2, steve_z))
                _aim_cam(c5, pos, tgt, roll=-0.04, frame=f)
            else:
                # Epic 135° sweeping bullet-time orbit around Steve during enchanted diamond slash!
                u = clamp((t - 11.85) / 3.35)
                ang = lerp(math.radians(-135), math.radians(-18), smootherstep(u))
                rad = lerp(3.4, 3.85, u)
                cx, cy = 0.0, lerp(9.5, 10.6, u)
                pos = Vector((cx + math.sin(ang) * rad, cy + math.cos(ang) * rad, lerp(1.15, 1.85, u))) + shake
                tgt = Vector((0.0, lerp(10.0, 12.2, smoothstep(u)), lerp(1.45, 2.0, pulse(t, 12.6, 0.6))))
                _aim_cam(c5, pos, tgt, roll=0.06 * sh_slash, frame=f)

        # CAM 6 (15.2 - 20.0s): Heroic backlit close-up on Steve -> low epic glide behind ALL 3 heroes under the bridge toward Portal!
        if f >= 905:
            if t < 17.55:
                # Intimate heroic low-angle close-up on Steve's face while he speaks!
                u = clamp((t - 15.2) / 2.35)
                pos = (lerp(-0.85, -0.55, u), lerp(8.35, 8.65, u), lerp(1.42, 1.48, u))
                tgt = (0.0, 10.4, 1.56)
                _aim_cam(c6, pos, tgt, frame=f)
            else:
                # Stay cleanly under the Z=2.75 bridge arch so all 3 heroes & the shimmering portal are framed heroically!
                u = clamp((t - 17.55) / 2.45)
                eu = smootherstep(u)
                pos = (lerp(-0.40, 0.0, eu), lerp(4.8, 6.8, eu), lerp(1.38, 1.92, eu))
                tgt = (0.0, lerp(11.0, 26.0, eu), lerp(1.45, 2.35, eu))
                _aim_cam(c6, pos, tgt, frame=f)


def smooth_all_fcurves():
    """Ensure every animated curve uses clean clamped Bezier interpolation for silky 60fps flow."""
    for act in bpy.data.actions:
        for fc in act.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "BEZIER"
                kp.handle_left_type = "AUTO_CLAMPED"
                kp.handle_right_type = "AUTO_CLAMPED"
