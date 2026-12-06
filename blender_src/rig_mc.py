"""
Cinema-grade Minecraft character rig builder for Blender 4.2+:
- True bendy arms & legs (subdivided + smooth Dual-Quaternion armature skinning)
- Micro-beveled voxel geometry that catches specular rim lighting
- Full 3D expressive face (tracking pupils, blinking eyelids, expressive eyebrows, audio lip-sync mouth)
- Iconic 3D character details: Jesse (suspenders + live torch), Petra (crimson bandana + scarf tail + gold-hilt sword),
  Steve (4-bone billowing cape + enchanted diamond sword), Ruin Skeleton (ribcage + glowing eyes + bow)
"""
import math
import bpy
import bmesh
from mathutils import Vector, Euler

PX = 0.058  # 1 MC pixel = 5.8cm -> 32px hero = 1.856m


# ---------------------------------------------------------------------------
# Material helpers
# ---------------------------------------------------------------------------
def _set_input(bsdf, name, val):
    if name in bsdf.inputs:
        bsdf.inputs[name].default_value = val


def make_pbr_mat(name, color, roughness=0.62, metallic=0.0, emission=None, emission_strength=0.0,
                 tex_albedo=None, tex_bump=None, bump_strength=0.18, coat=0.0):
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    _set_input(bsdf, "Base Color", (*color[:3], 1.0))
    _set_input(bsdf, "Roughness", roughness)
    _set_input(bsdf, "Metallic", metallic)
    if coat > 0.0:
        _set_input(bsdf, "Coat Weight", coat)
        _set_input(bsdf, "Coat Roughness", 0.15)

    if tex_albedo:
        img_node = nt.nodes.new("ShaderNodeTexImage")
        img = bpy.data.images.load(tex_albedo, check_existing=True)
        img_node.image = img
        img_node.interpolation = "Closest"
        nt.links.new(img_node.outputs["Color"], bsdf.inputs["Base Color"])

    if tex_bump:
        b_img = nt.nodes.new("ShaderNodeTexImage")
        img = bpy.data.images.load(tex_bump, check_existing=True)
        img.colorspace_settings.name = "Non-Color"
        b_img.image = img
        b_img.interpolation = "Cubic"
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = bump_strength
        bump.inputs["Distance"].default_value = 0.015
        nt.links.new(b_img.outputs["Color"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    if emission is not None and emission_strength > 0.0:
        _set_input(bsdf, "Emission Color", (*emission[:3], 1.0))
        _set_input(bsdf, "Emission Strength", emission_strength)

    return mat


# ---------------------------------------------------------------------------
# Geometry primitives
# ---------------------------------------------------------------------------
def _beveled_box(name, size_xyz, center=(0, 0, 0), bevel=0.007, mat=None, collection=None):
    mesh = bpy.data.meshes.new(name + "_mesh")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    sx, sy, sz = size_xyz
    for v in bm.verts:
        v.co.x = v.co.x * sx + center[0]
        v.co.y = v.co.y * sy + center[1]
        v.co.z = v.co.z * sz + center[2]
    if bevel > 0.0:
        bmesh.ops.bevel(
            bm,
            geom=list(bm.edges),
            offset=min(bevel, min(sx, sy, sz) * 0.18),
            segments=2,
            affect="EDGES",
            clamp_overlap=True,
        )
    bm.to_mesh(mesh)
    bm.free()
    # Add clean box UVs
    uv_layer = mesh.uv_layers.new(name="UVMap")
    for poly in mesh.polygons:
        n = poly.normal
        ax = max(range(3), key=lambda i: abs(n[i]))
        for li in poly.loop_indices:
            co = mesh.vertices[mesh.loops[li].vertex_index].co
            if ax == 0:
                u, v = (co.y - center[1]) / max(sy, 1e-4) + 0.5, (co.z - center[2]) / max(sz, 1e-4) + 0.5
            elif ax == 1:
                u, v = (co.x - center[0]) / max(sx, 1e-4) + 0.5, (co.z - center[2]) / max(sz, 1e-4) + 0.5
            else:
                u, v = (co.x - center[0]) / max(sx, 1e-4) + 0.5, (co.y - center[1]) / max(sy, 1e-4) + 0.5
            uv_layer.data[li].uv = (u, 1.0 - v)

    obj = bpy.data.objects.new(name, mesh)
    (collection or bpy.context.scene.collection).objects.link(obj)
    if mat:
        obj.data.materials.append(mat)
    # Smooth shading on micro-bevel edges only? Flat faces look crispest with weighted normals / auto smooth
    for p in mesh.polygons:
        p.use_smooth = False
    return obj


def _make_bendy_limb(name, width, depth, length, z_top, x_off, mat_upper, mat_lower,
                     armature_obj, upper_bone, lower_bone, collection, segs=14, sleeve_ratio=0.45):
    """
    Create a subdivided voxel limb extending downward from z_top to z_top - length,
    smoothly weighted across elbow/knee joint for silky Dual-Quaternion bending.
    """
    mesh = bpy.data.meshes.new(name + "_mesh")
    bm = bmesh.new()
    hw, hd = width * 0.5, depth * 0.5
    rings = []
    # Concentrate ring cuts near the midpoint (joint) for smooth curvature
    zs = []
    for i in range(segs + 1):
        t = i / segs
        # Subtle clustering near t=0.5
        s = t + 0.14 * math.sin(2.0 * math.pi * t) / (2.0 * math.pi)
        zs.append(z_top - s * length)

    for z in zs:
        r = [
            bm.verts.new((x_off - hw, -hd, z)),
            bm.verts.new((x_off + hw, -hd, z)),
            bm.verts.new((x_off + hw, +hd, z)),
            bm.verts.new((x_off - hw, +hd, z)),
        ]
        rings.append(r)

    for i in range(segs):
        a, b = rings[i], rings[i + 1]
        for k in range(4):
            kn = (k + 1) % 4
            f = bm.faces.new((a[k], a[kn], b[kn], b[k]))
            # Assign sleeve vs skin/lower material
            t_mid = (i + 0.5) / segs
            f.material_index = 0 if t_mid < sleeve_ratio else 1

    # Cap top and bottom
    f_top = bm.faces.new((rings[0][3], rings[0][2], rings[0][1], rings[0][0]))
    f_top.material_index = 0
    f_bot = bm.faces.new((rings[-1][0], rings[-1][1], rings[-1][2], rings[-1][3]))
    f_bot.material_index = 1

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    # Clean UVs
    uv_layer = mesh.uv_layers.new(name="UVMap")
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            co = mesh.vertices[mesh.loops[li].vertex_index].co
            u = ((co.x - x_off) / max(width, 1e-4) + 0.5 + (co.y / max(depth, 1e-4) + 0.5)) * 0.5
            v = (z_top - co.z) / max(length, 1e-4)
            uv_layer.data[li].uv = (u, v)

    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    obj.data.materials.append(mat_upper)
    obj.data.materials.append(mat_lower)

    # Smooth vertex weights around the elbow/knee joint
    vg_up = obj.vertex_groups.new(name=upper_bone)
    vg_lo = obj.vertex_groups.new(name=lower_bone)
    z_mid = z_top - length * 0.50
    blend_half = length * 0.19
    for v in mesh.vertices:
        dz = (v.co.z - z_mid) / blend_half
        t = max(0.0, min(1.0, 0.5 - 0.5 * dz))  # 0 at top, 1 at bottom
        w_lo = 0.5 - 0.5 * math.cos(math.pi * t)
        w_up = 1.0 - w_lo
        if w_up > 0.001:
            vg_up.add([v.index], w_up, "REPLACE")
        if w_lo > 0.001:
            vg_lo.add([v.index], w_lo, "REPLACE")

    obj.parent = armature_obj
    for p in mesh.polygons:
        p.use_smooth = True
    es = obj.modifiers.new("EdgeSplit", "EDGE_SPLIT")
    es.use_edge_angle = True
    es.split_angle = math.radians(52.0)
    mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = armature_obj
    mod.use_deform_preserve_volume = True
    return obj


def _make_bendy_torso(name, width, depth, length, z_bot, mat_torso, armature_obj,
                      pelvis_bone, chest_bone, collection):
    """Subdivided torso weighted cleanly between pelvis and chest so spine twists/bends smoothly."""
    mesh = bpy.data.meshes.new(name + "_mesh")
    bm = bmesh.new()
    hw, hd = width * 0.5, depth * 0.5
    segs = 8
    rings = []
    for i in range(segs + 1):
        z = z_bot + (i / segs) * length
        rings.append([
            bm.verts.new((-hw, -hd, z)),
            bm.verts.new((+hw, -hd, z)),
            bm.verts.new((+hw, +hd, z)),
            bm.verts.new((-hw, +hd, z)),
        ])
    for i in range(segs):
        a, b = rings[i], rings[i + 1]
        for k in range(4):
            kn = (k + 1) % 4
            bm.faces.new((a[k], a[kn], b[kn], b[k]))
    bm.faces.new((rings[0][0], rings[0][1], rings[0][2], rings[0][3]))
    bm.faces.new((rings[-1][3], rings[-1][2], rings[-1][1], rings[-1][0]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    uv_layer = mesh.uv_layers.new(name="UVMap")
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            co = mesh.vertices[mesh.loops[li].vertex_index].co
            u = (co.x / max(width, 1e-4)) + 0.5
            v = (co.z - z_bot) / max(length, 1e-4)
            uv_layer.data[li].uv = (u, v)

    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    obj.data.materials.append(mat_torso)

    vg_pel = obj.vertex_groups.new(name=pelvis_bone)
    vg_chs = obj.vertex_groups.new(name=chest_bone)
    for v in mesh.vertices:
        t = (v.co.z - z_bot) / max(length, 1e-4)
        w_chs = max(0.0, min(1.0, (t - 0.18) / 0.55))
        w_chs = 0.5 - 0.5 * math.cos(math.pi * w_chs)
        w_pel = 1.0 - w_chs
        if w_pel > 0.001:
            vg_pel.add([v.index], w_pel, "REPLACE")
        if w_chs > 0.001:
            vg_chs.add([v.index], w_chs, "REPLACE")

    obj.parent = armature_obj
    for p in mesh.polygons:
        p.use_smooth = True
    es = obj.modifiers.new("EdgeSplit", "EDGE_SPLIT")
    es.use_edge_angle = True
    es.split_angle = math.radians(52.0)
    mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = armature_obj
    mod.use_deform_preserve_volume = True
    return obj


def _parent_to_bone(obj, arm_obj, bone_name):
    obj.parent = arm_obj
    obj.parent_type = "BONE"
    obj.parent_bone = bone_name
    # Reset inverse so local coords are relative to bone tail (Blender BONE parenting uses bone tail!)
    # To make coordinates clean relative to bone HEAD, shift by -bone.length along bone's local +Y
    bone = arm_obj.data.bones[bone_name]
    obj.matrix_parent_inverse.identity()
    obj.location.y -= bone.length


# ---------------------------------------------------------------------------
# Voxel weapons & props (true stepped 3D pixel art!)
# ---------------------------------------------------------------------------
def build_voxel_sword(name, collection, blade_col=(0.14, 0.85, 0.92), edge_col=(0.45, 0.98, 1.0),
                      hilt_col=(0.85, 0.65, 0.18), grip_col=(0.32, 0.20, 0.12),
                      enchanted=False):
    """Build a crisp 3D stepped Minecraft sword pointing along +Y (forward) with grip at origin."""
    root = bpy.data.objects.new(name, None)
    collection.objects.link(root)

    mat_blade = make_pbr_mat(
        f"{name}_blade", blade_col, roughness=0.16, metallic=0.88,
        emission=edge_col if enchanted else None,
        emission_strength=2.2 if enchanted else 0.0, coat=0.5
    )
    mat_core = make_pbr_mat(
        f"{name}_core", edge_col, roughness=0.10, metallic=0.75,
        emission=(0.35, 0.88, 1.0) if enchanted else None,
        emission_strength=5.5 if enchanted else 0.0, coat=0.8
    )
    mat_hilt = make_pbr_mat(f"{name}_hilt", hilt_col, roughness=0.28, metallic=0.92)
    mat_grip = make_pbr_mat(f"{name}_grip", grip_col, roughness=0.78, metallic=0.0)

    s = 0.052  # voxel size on sword
    # Pommel + grip (along -Y to +Y)
    parts = [
        ("pommel", (s * 1.4, s * 1.4, s * 1.4), (0, -s * 1.4, 0), mat_hilt),
        ("grip", (s * 0.95, s * 2.4, s * 0.95), (0, 0.0, 0), mat_grip),
        ("guard_c", (s * 1.3, s * 1.1, s * 3.6), (0, s * 1.5, 0), mat_hilt),
        ("guard_t", (s * 1.1, s * 1.6, s * 1.0), (0, s * 1.9, s * 1.5), mat_hilt),
        ("guard_b", (s * 1.1, s * 1.6, s * 1.0), (0, s * 1.9, -s * 1.5), mat_hilt),
        # Stepped wide blade + fuller + sharp tip
        ("blade_base", (s * 0.55, s * 9.8, s * 1.75), (0, s * 6.8, 0), mat_blade),
        ("blade_mid", (s * 0.72, s * 8.6, s * 0.85), (0, s * 6.4, 0), mat_core),
        ("blade_tip1", (s * 0.45, s * 2.2, s * 1.15), (0, s * 12.2, 0), mat_blade),
        ("blade_tip2", (s * 0.35, s * 1.3, s * 0.55), (0, s * 13.5, 0), mat_core),
    ]
    for pn, sz, ctr, m in parts:
        o = _beveled_box(f"{name}_{pn}", sz, center=ctr, bevel=0.004, mat=m, collection=collection)
        o.parent = root

    if enchanted:
        # Real cyan glow cast from enchanted diamond sword onto Steve & stone floor
        ld = bpy.data.lights.new(f"{name}_glow", type="POINT")
        ld.color = (0.30, 0.82, 1.0)
        ld.energy = 26.0
        ld.shadow_soft_size = 0.25
        lo = bpy.data.objects.new(f"{name}_glow", ld)
        lo.location = (0, s * 7.5, 0)
        collection.objects.link(lo)
        lo.parent = root

    return root


def build_voxel_torch(name, collection):
    """3D Minecraft torch with sculpted glowing flame + live flickering warm point light."""
    root = bpy.data.objects.new(name, None)
    collection.objects.link(root)

    mat_stick = make_pbr_mat(f"{name}_stick", (0.34, 0.21, 0.11), roughness=0.82)
    mat_ember = make_pbr_mat(f"{name}_ember", (0.95, 0.42, 0.08), roughness=0.4,
                             emission=(1.0, 0.45, 0.08), emission_strength=8.0)
    mat_flame = make_pbr_mat(f"{name}_flame", (1.0, 0.82, 0.32), roughness=0.2,
                             emission=(1.0, 0.72, 0.20), emission_strength=26.0)

    stick = _beveled_box(f"{name}_stick", (0.09, 0.09, 0.54), center=(0, 0, 0.22), bevel=0.005,
                         mat=mat_stick, collection=collection)
    stick.parent = root
    ember = _beveled_box(f"{name}_ember", (0.105, 0.105, 0.10), center=(0, 0, 0.51), bevel=0.006,
                         mat=mat_ember, collection=collection)
    ember.parent = root
    flame1 = _beveled_box(f"{name}_flame1", (0.095, 0.095, 0.13), center=(0, 0, 0.61), bevel=0.015,
                          mat=mat_flame, collection=collection)
    flame1.parent = root
    flame2 = _beveled_box(f"{name}_flame2", (0.055, 0.055, 0.09), center=(0.01, 0.01, 0.70), bevel=0.012,
                          mat=mat_flame, collection=collection)
    flame2.parent = root

    ld = bpy.data.lights.new(f"{name}_light", type="POINT")
    ld.color = (1.0, 0.56, 0.18)
    ld.energy = 115.0
    ld.shadow_soft_size = 0.28
    lo = bpy.data.objects.new(f"{name}_light", ld)
    lo.location = (0, 0, 0.66)
    collection.objects.link(lo)
    lo.parent = root

    return root, lo, flame1, flame2


def build_voxel_bow(name, collection):
    """Curved 3D voxel bow + taut string held in left hand."""
    root = bpy.data.objects.new(name, None)
    collection.objects.link(root)
    mat_wood = make_pbr_mat(f"{name}_wood", (0.36, 0.23, 0.12), roughness=0.76)
    mat_str = make_pbr_mat(f"{name}_str", (0.85, 0.85, 0.88), roughness=0.45,
                           emission=(0.7, 0.85, 1.0), emission_strength=0.6)
    segs = [
        ((0.05, 0.06, 0.26), (0, 0.05, 0.0), 0.0),
        ((0.05, 0.06, 0.24), (0, -0.02, 0.22), 0.42),
        ((0.05, 0.06, 0.24), (0, -0.02, -0.22), -0.42),
        ((0.045, 0.055, 0.22), (0, -0.14, 0.40), 0.82),
        ((0.045, 0.055, 0.22), (0, -0.14, -0.40), -0.82),
    ]
    for i, (sz, loc, rx) in enumerate(segs):
        o = _beveled_box(f"{name}_seg{i}", sz, center=(0, 0, 0), bevel=0.004, mat=mat_wood, collection=collection)
        o.location = loc
        o.rotation_euler = (rx, 0, 0)
        o.parent = root
    # Bowstring
    s_top = _beveled_box(f"{name}_str_top", (0.012, 0.012, 0.48), center=(0, -0.22, 0.23), bevel=0.0,
                         mat=mat_str, collection=collection)
    s_bot = _beveled_box(f"{name}_str_bot", (0.012, 0.012, 0.48), center=(0, -0.22, -0.23), bevel=0.0,
                         mat=mat_str, collection=collection)
    s_top.parent = root
    s_bot.parent = root
    return root, s_top, s_bot


def build_voxel_arrow(name, collection, glow=True):
    """3D arrow pointing along +Y with glowing icy-cyan tip."""
    root = bpy.data.objects.new(name, None)
    collection.objects.link(root)
    mat_shaft = make_pbr_mat(f"{name}_shaft", (0.45, 0.30, 0.16), roughness=0.72)
    mat_tip = make_pbr_mat(f"{name}_tip", (0.65, 0.92, 1.0), roughness=0.18, metallic=0.85,
                           emission=(0.35, 0.85, 1.0) if glow else None,
                           emission_strength=5.0 if glow else 0.0)
    mat_fletch = make_pbr_mat(f"{name}_fletch", (0.92, 0.92, 0.95), roughness=0.65)
    shaft = _beveled_box(f"{name}_shaft", (0.032, 0.72, 0.032), center=(0, 0.0, 0), bevel=0.003,
                         mat=mat_shaft, collection=collection)
    tip = _beveled_box(f"{name}_tip", (0.075, 0.14, 0.075), center=(0, 0.40, 0), bevel=0.004,
                       mat=mat_tip, collection=collection)
    f1 = _beveled_box(f"{name}_f1", (0.11, 0.14, 0.016), center=(0, -0.32, 0), bevel=0.002,
                      mat=mat_fletch, collection=collection)
    f2 = _beveled_box(f"{name}_f2", (0.016, 0.14, 0.11), center=(0, -0.32, 0), bevel=0.002,
                      mat=mat_fletch, collection=collection)
    for o in (shaft, tip, f1, f2):
        o.parent = root
    return root


# ---------------------------------------------------------------------------
# Main Hero & Skeleton Rig Factory
# ---------------------------------------------------------------------------
def build_mc_hero(name, style, tex_paths, collection, has_cape=False):
    """
    Build a fully rigged bendy MC hero ('jesse', 'petra', 'steve') with 3D expressive face.
    Returns dict with armature, pose bones, face controllers, weapon sockets, and cape bones.
    """
    # Palette & styling per hero
    cfg = {
        "jesse": dict(
            skin=(0.86, 0.64, 0.49), hair=(0.24, 0.14, 0.08), eye=(0.14, 0.62, 0.24),
            shirt_tex="jesse_shirt", pants_tex="jesse_pants",
            sleeve_col=(0.86, 0.85, 0.82), boot_col=(0.24, 0.17, 0.13),
            arm_w=3.8 * PX, sleeve_ratio=0.42, beard=False, bandana=False, pauldron=False,
        ),
        "petra": dict(
            skin=(0.89, 0.69, 0.56), hair=(0.56, 0.16, 0.08), eye=(0.20, 0.56, 0.36),
            shirt_tex="petra_tunic", pants_tex="petra_pants",
            sleeve_col=(0.18, 0.29, 0.33), boot_col=(0.18, 0.13, 0.11),
            arm_w=3.3 * PX, sleeve_ratio=0.52, beard=False, bandana=True, pauldron=True,
        ),
        "steve": dict(
            skin=(0.76, 0.54, 0.40), hair=(0.17, 0.10, 0.06), eye=(0.20, 0.36, 0.78),
            shirt_tex="steve_shirt", pants_tex="steve_pants",
            sleeve_col=(0.13, 0.62, 0.68), boot_col=(0.26, 0.26, 0.28),
            arm_w=4.0 * PX, sleeve_ratio=0.38, beard=True, bandana=False, pauldron=False,
        ),
    }[style]

    # Create Armature
    arm_data = bpy.data.armatures.new(f"{name}_Arm")
    arm_obj = bpy.data.objects.new(f"{name}_Rig", arm_data)
    collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones

    def add_bone(bname, head, tail, parent=None, connect=False):
        b = eb.new(bname)
        b.head = Vector(head)
        b.tail = Vector(tail)
        b.roll = 0.0
        if parent is not None:
            b.parent = eb[parent]
            b.use_connect = connect
        return b

    z_hip = 12 * PX
    z_waist = 17.5 * PX
    z_neck = 24 * PX
    z_head_top = 32 * PX
    arm_x = 4 * PX + cfg["arm_w"] * 0.5
    leg_x = 2 * PX

    add_bone("root", (0, 0, 0), (0, 0, 0.25))
    add_bone("pelvis", (0, 0, z_hip), (0, 0, z_waist), "root")
    add_bone("chest", (0, 0, z_waist), (0, 0, z_neck), "pelvis", True)
    add_bone("head", (0, 0, z_neck), (0, 0, z_head_top), "chest", True)

    # Arms (upper + forearm + hand socket)
    for side, sx in (("R", +arm_x), ("L", -arm_x)):
        z_sh = z_neck - 1.2 * PX
        z_el = z_sh - 5.6 * PX
        z_wr = z_sh - 11.2 * PX
        add_bone(f"upper_arm_{side}", (sx, 0, z_sh), (sx, 0, z_el), "chest")
        add_bone(f"forearm_{side}", (sx, 0, z_el), (sx, 0, z_wr), f"upper_arm_{side}", True)
        add_bone(f"hand_{side}", (sx, 0, z_wr), (sx, 0.14, z_wr), f"forearm_{side}", True)

    # Legs (thigh + shin)
    for side, sx in (("R", +leg_x), ("L", -leg_x)):
        z_kn = 6 * PX
        add_bone(f"thigh_{side}", (sx, 0, z_hip), (sx, 0, z_kn), "pelvis")
        add_bone(f"shin_{side}", (sx, 0, z_kn), (sx, 0, 0.0), f"thigh_{side}", True)

    # Optional Cape / Bandana tail bones
    if has_cape:
        add_bone("cape_1", (0, -2.2 * PX, z_neck - 0.8 * PX), (0, -2.5 * PX, z_neck - 5.0 * PX), "chest")
        add_bone("cape_2", (0, -2.5 * PX, z_neck - 5.0 * PX), (0, -2.8 * PX, z_neck - 9.5 * PX), "cape_1", True)
        add_bone("cape_3", (0, -2.8 * PX, z_neck - 9.5 * PX), (0, -3.1 * PX, z_neck - 14.0 * PX), "cape_2", True)
    if cfg["bandana"]:
        add_bone("scarf_1", (0, -4.1 * PX, z_neck + 5.0 * PX), (0, -5.6 * PX, z_neck + 3.4 * PX), "head")
        add_bone("scarf_2", (0, -5.6 * PX, z_neck + 3.4 * PX), (0, -7.2 * PX, z_neck + 1.5 * PX), "scarf_1", True)

    bpy.ops.object.mode_set(mode="OBJECT")
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "XYZ"

    # Materials
    m_skin = make_pbr_mat(f"{name}_skin", cfg["skin"], roughness=0.58)
    m_hair = make_pbr_mat(f"{name}_hair", cfg["hair"], roughness=0.68)
    m_shirt = make_pbr_mat(
        f"{name}_shirt", cfg["sleeve_col"], roughness=0.72,
        tex_albedo=tex_paths[f"{cfg['shirt_tex']}_albedo"],
        tex_bump=tex_paths[f"{cfg['shirt_tex']}_bump"], bump_strength=0.14
    )
    m_sleeve = make_pbr_mat(f"{name}_sleeve", cfg["sleeve_col"], roughness=0.74)
    m_pants = make_pbr_mat(
        f"{name}_pants", (0.2, 0.25, 0.35), roughness=0.78,
        tex_albedo=tex_paths[f"{cfg['pants_tex']}_albedo"],
        tex_bump=tex_paths[f"{cfg['pants_tex']}_bump"], bump_strength=0.16
    )
    m_boot = make_pbr_mat(f"{name}_boot", cfg["boot_col"], roughness=0.62)
    m_white = make_pbr_mat(f"{name}_sclera", (0.96, 0.96, 0.98), roughness=0.18, coat=0.4)
    m_iris = make_pbr_mat(f"{name}_iris", cfg["eye"], roughness=0.12, coat=0.6)
    m_pupil = make_pbr_mat(f"{name}_pupil", (0.04, 0.04, 0.06), roughness=0.08, coat=0.9)
    m_catch = make_pbr_mat(f"{name}_catch", (1.0, 1.0, 1.0), roughness=0.05,
                           emission=(1.0, 1.0, 1.0), emission_strength=1.5)
    m_mouth_in = make_pbr_mat(f"{name}_mouth_in", (0.14, 0.05, 0.06), roughness=0.85)
    m_lip = make_pbr_mat(f"{name}_lip", (cfg["skin"][0] * 0.72, cfg["skin"][1] * 0.62, cfg["skin"][2] * 0.58), roughness=0.52)

    # 1. Bendy Torso + Bendy Limbs
    _make_bendy_torso(f"{name}_torso", 8 * PX, 4 * PX, 12 * PX, z_hip, m_shirt, arm_obj, "pelvis", "chest", collection)

    for side, sx in (("R", +arm_x), ("L", -arm_x)):
        _make_bendy_limb(
            f"{name}_arm_{side}", cfg["arm_w"], 3.8 * PX, 11.6 * PX, z_neck - 0.2 * PX, sx,
            m_sleeve, m_skin, arm_obj, f"upper_arm_{side}", f"forearm_{side}", collection,
            segs=14, sleeve_ratio=cfg["sleeve_ratio"]
        )

    for side, sx in (("R", +leg_x), ("L", -leg_x)):
        _make_bendy_limb(
            f"{name}_leg_{side}", 3.92 * PX, 3.95 * PX, 12 * PX, z_hip, sx,
            m_pants, m_boot, arm_obj, f"thigh_{side}", f"shin_{side}", collection,
            segs=14, sleeve_ratio=0.76
        )

    # 2. Head & 3D Layered Hair + Expressive 3D Face (parented to 'head' bone)
    head_grp = bpy.data.objects.new(f"{name}_head_grp", None)
    collection.objects.link(head_grp)
    _parent_to_bone(head_grp, arm_obj, "head")

    # Head base cube centered at (0, 0, 4*PX) in head-bone local space? Wait:
    # In Blender, bone 'head' goes along +Z in armature space, which is bone's LOCAL +Y!
    # Wait: let's double check Blender bone local axes!
    # An edit bone from (0,0,z_neck) to (0,0,z_head_top) has:
    #   bone local +Y = world +Z (up)
    #   bone local +X = world +X (right)
    #   bone local +Z = world -Y (back)  -> so world +Y (forward!) is bone local -Z!
    # Instead of doing mental gymnastics with bone-local axes, let's parent an Empty with
    # a Child Of / Copy Transforms or clean Euler fix, OR simply align head_grp:
    # Actually: bone local X = +X, local Y = +Z, local Z = -Y.
    # If we set head_grp.rotation_euler = (-math.pi / 2, 0, 0), wait:
    # Rotating a point (x, y, z) by Rx(+90 deg) maps (x, y, z) -> (x, -z, y) in bone space:
    #   local_x -> bone_x = world +X
    #   local_y -> bone_-z = world +Y (FORWARD!)
    #   local_z -> bone_+y = world +Z (UP!)
    # Let's verify: R_x(+90°) * (0, 1, 0) = (0, 0, 1)? Wait:
    #   Rx(a) = [[1, 0, 0], [0, cos a, -sin a], [0, sin a, cos a]]
    #   For a = -90°: cos=0, sin=-1 -> (x, y, z) -> (x, z, -y) ->
    #     (1,0,0) -> bone(1,0,0) = world +X
    #     (0,1,0) -> bone(0,0,-1) = world +Y (FORWARD!)
    #     (0,0,1) -> bone(0,1,0) = world +Z (UP!)
    # YES!! Rx(-90°) maps standard (X=Right, Y=Forward, Z=Up) EXACTLY into bone local space!
    head_grp.rotation_euler = (-math.pi * 0.5, 0.0, 0.0)

    head_cube = _beveled_box(f"{name}_head", (8 * PX, 8 * PX, 8 * PX), center=(0, 0, 4 * PX),
                             bevel=0.008, mat=m_skin, collection=collection)
    head_cube.parent = head_grp

    # 3D Sculpted Hair cap & bangs
    hair_top = _beveled_box(f"{name}_hair_top", (8.6 * PX, 8.6 * PX, 2.3 * PX), center=(0, -0.1 * PX, 7.2 * PX),
                            bevel=0.006, mat=m_hair, collection=collection)
    hair_back = _beveled_box(f"{name}_hair_back", (8.6 * PX, 2.4 * PX, 6.2 * PX), center=(0, -3.3 * PX, 4.7 * PX),
                             bevel=0.006, mat=m_hair, collection=collection)
    hair_side_l = _beveled_box(f"{name}_hair_sL", (1.2 * PX, 5.2 * PX, 4.2 * PX), center=(-4.0 * PX, -1.6 * PX, 5.3 * PX),
                               bevel=0.005, mat=m_hair, collection=collection)
    hair_side_r = _beveled_box(f"{name}_hair_sR", (1.2 * PX, 5.2 * PX, 4.2 * PX), center=(+4.0 * PX, -1.6 * PX, 5.3 * PX),
                               bevel=0.005, mat=m_hair, collection=collection)
    for o in (hair_top, hair_back, hair_side_l, hair_side_r):
        o.parent = head_grp

    # Hero-specific hair/headgear flair
    if style == "jesse":
        # Spiky bangs across forehead
        for bx, bh in [(-2.6, 1.3), (-0.8, 1.7), (1.1, 1.5), (2.8, 1.2)]:
            sp = _beveled_box(f"{name}_bang_{bx:.1f}", (1.7 * PX, 1.1 * PX, bh * PX),
                              center=(bx * PX, 4.15 * PX, (6.5 - bh * 0.25) * PX), bevel=0.004,
                              mat=m_hair, collection=collection)
            sp.parent = head_grp
    elif style == "steve":
        # Classic stepped bangs + clean 3D goatee framing the mouth neatly
        for bx, bh in [(-3.0, 1.35), (3.0, 1.35), (0.0, 0.95)]:
            sp = _beveled_box(f"{name}_sbang_{bx:.1f}", (2.4 * PX, 0.85 * PX, bh * PX),
                              center=(bx * PX, 4.10 * PX, 6.42 * PX), bevel=0.004, mat=m_hair, collection=collection)
            sp.parent = head_grp
        m_beard = make_pbr_mat(f"{name}_beard", (0.28, 0.17, 0.11), roughness=0.72)
        b_chin = _beveled_box(f"{name}_chin", (3.8 * PX, 0.20 * PX, 0.72 * PX),
                              center=(0, 4.00 * PX, 0.62 * PX), bevel=0.002, mat=m_beard, collection=collection)
        b_l = _beveled_box(f"{name}_bL", (0.78 * PX, 0.20 * PX, 1.48 * PX),
                           center=(-1.52 * PX, 4.00 * PX, 1.38 * PX), bevel=0.002, mat=m_beard, collection=collection)
        b_r = _beveled_box(f"{name}_bR", (0.78 * PX, 0.20 * PX, 1.48 * PX),
                           center=(+1.52 * PX, 4.00 * PX, 1.38 * PX), bevel=0.002, mat=m_beard, collection=collection)
        for o in (b_chin, b_l, b_r):
            o.parent = head_grp
    elif style == "petra":
        # Iconic crimson bandana around forehead + sleek side-swept bangs above eyebrows!
        m_band = make_pbr_mat(f"{name}_bandana", (0.72, 0.10, 0.12), roughness=0.66)
        band = _beveled_box(f"{name}_band_ring", (8.9 * PX, 8.9 * PX, 1.55 * PX), center=(0, 0, 6.25 * PX),
                            bevel=0.005, mat=m_band, collection=collection)
        band.parent = head_grp
        # Sleek stepped auburn side bangs peeking cleanly above brow
        fringe1 = _beveled_box(f"{name}_fringe1", (2.6 * PX, 0.85 * PX, 1.05 * PX),
                               center=(-2.8 * PX, 4.10 * PX, 5.42 * PX), bevel=0.004, mat=m_hair, collection=collection)
        fringe2 = _beveled_box(f"{name}_fringe2", (1.6 * PX, 0.80 * PX, 1.55 * PX),
                               center=(-3.5 * PX, 4.08 * PX, 4.85 * PX), bevel=0.004, mat=m_hair, collection=collection)
        fringe1.parent = head_grp
        fringe2.parent = head_grp
        # Scarf tail segments parented to scarf_1 and scarf_2
        for bi, bname in enumerate(("scarf_1", "scarf_2")):
            sg = bpy.data.objects.new(f"{name}_{bname}_grp", None)
            collection.objects.link(sg)
            _parent_to_bone(sg, arm_obj, bname)
            st = _beveled_box(f"{name}_{bname}_mesh", (1.6 * PX, 2.3 * PX, 0.45 * PX),
                              center=(0, 1.15 * PX, 0), bevel=0.004, mat=m_band, collection=collection)
            st.parent = sg

    # --- 3D Expressive Eyes, Eyelids, Eyebrows & Lip-Sync Mouth ---
    face = {}
    y_face = 4.02 * PX
    z_eye = 3.75 * PX
    eye_dx = 2.05 * PX

    for side, sx in (("L", -eye_dx), ("R", +eye_dx)):
        # White sclera backing
        scl = _beveled_box(f"{name}_sclera_{side}", (2.15 * PX, 0.22 * PX, 1.25 * PX),
                           center=(sx, y_face - 0.04 * PX, z_eye), bevel=0.002, mat=m_white, collection=collection)
        scl.parent = head_grp

        # Movable iris + pupil + specular catchlight
        eye_ctrl = bpy.data.objects.new(f"{name}_eye_ctrl_{side}", None)
        eye_ctrl.location = (sx, y_face + 0.06 * PX, z_eye)
        collection.objects.link(eye_ctrl)
        eye_ctrl.parent = head_grp
        face[f"eye_{side}"] = eye_ctrl

        ir = _beveled_box(f"{name}_iris_{side}", (1.12 * PX, 0.16 * PX, 1.12 * PX),
                          center=(0, 0, 0), bevel=0.002, mat=m_iris, collection=collection)
        pu = _beveled_box(f"{name}_pupil_{side}", (0.62 * PX, 0.12 * PX, 0.68 * PX),
                          center=(0, 0.04 * PX, 0), bevel=0.001, mat=m_pupil, collection=collection)
        cl = _beveled_box(f"{name}_catch_{side}", (0.24 * PX, 0.08 * PX, 0.24 * PX),
                          center=(0.24 * PX, 0.08 * PX, 0.26 * PX), bevel=0.0, mat=m_catch, collection=collection)
        for o in (ir, pu, cl):
            o.parent = eye_ctrl

        # Upper eyelid (scales/slides down for blinking)
        lid = _beveled_box(f"{name}_lid_{side}", (2.30 * PX, 0.34 * PX, 1.35 * PX),
                           center=(0, 0, -0.675 * PX), bevel=0.002, mat=m_skin, collection=collection)
        lid.location = (sx, y_face + 0.06 * PX, z_eye + 0.66 * PX)
        lid.scale = (1.0, 1.0, 0.05)  # 0.05 = open, 1.0 = closed blink!
        lid.parent = head_grp
        face[f"lid_{side}"] = lid

        # 3D sculpted expressive eyebrow
        brow = _beveled_box(f"{name}_brow_{side}", (2.35 * PX, 0.42 * PX, 0.52 * PX),
                            center=(0, 0, 0), bevel=0.003, mat=m_hair, collection=collection)
        brow.location = (sx, y_face + 0.18 * PX, z_eye + 0.96 * PX)
        brow.parent = head_grp
        face[f"brow_{side}"] = brow

    # 3D Mouth with clean slim cinema styling + audio lip-sync scaling
    mouth_grp = bpy.data.objects.new(f"{name}_mouth_grp", None)
    mouth_grp.location = (0.0, y_face + 0.02 * PX, 1.62 * PX)
    collection.objects.link(mouth_grp)
    mouth_grp.parent = head_grp
    face["mouth"] = mouth_grp

    # Slim flush mouth interior + subtle lip trim
    m_in = _beveled_box(f"{name}_mouth_in", (1.95 * PX, 0.12 * PX, 0.92 * PX),
                        center=(0, 0, 0), bevel=0.001, mat=m_mouth_in, collection=collection)
    m_lip = _beveled_box(f"{name}_mouth_lip", (2.05 * PX, 0.10 * PX, 0.18 * PX),
                         center=(0, 0.02 * PX, -0.48 * PX), bevel=0.001, mat=m_lip, collection=collection)
    m_in.parent = mouth_grp
    m_lip.parent = mouth_grp
    mouth_grp.scale = (1.0, 1.0, 0.16)

    # 3. Hero-specific torso 3D accessories (pauldron / belt / cape)
    chest_grp = bpy.data.objects.new(f"{name}_chest_grp", None)
    collection.objects.link(chest_grp)
    _parent_to_bone(chest_grp, arm_obj, "chest")
    chest_grp.rotation_euler = (-math.pi * 0.5, 0.0, 0.0)

    if cfg["pauldron"]:
        m_leath = make_pbr_mat(f"{name}_pauldron", (0.34, 0.20, 0.11), roughness=0.62)
        m_gold = make_pbr_mat(f"{name}_goldtrim", (0.86, 0.68, 0.20), roughness=0.25, metallic=0.92)
        pld = _beveled_box(f"{name}_pld_L", (2.6 * PX, 4.7 * PX, 2.2 * PX),
                           center=(-4.5 * PX, 0, 5.5 * PX), bevel=0.006, mat=m_leath, collection=collection)
        pld_g = _beveled_box(f"{name}_pld_trim", (2.7 * PX, 4.8 * PX, 0.45 * PX),
                             center=(-4.5 * PX, 0, 4.55 * PX), bevel=0.003, mat=m_gold, collection=collection)
        pld.parent = chest_grp
        pld_g.parent = chest_grp

    if has_cape:
        m_cape = make_pbr_mat(f"{name}_cape", (0.10, 0.17, 0.38), roughness=0.72,
                              tex_albedo=tex_paths["steve_cape_albedo"],
                              tex_bump=tex_paths["steve_cape_bump"], bump_strength=0.14)
        m_clasp = make_pbr_mat(f"{name}_clasp", (0.90, 0.72, 0.24), roughness=0.25, metallic=0.92)
        # Gold shoulder clasps
        for cx in (-2.8 * PX, +2.8 * PX):
            cl = _beveled_box(f"{name}_clasp_{cx:.2f}", (1.1 * PX, 0.7 * PX, 0.7 * PX),
                              center=(cx, 2.05 * PX, 5.7 * PX), bevel=0.003, mat=m_clasp, collection=collection)
            cl.parent = chest_grp
        # 3 articulated cape panels along cape_1, cape_2, cape_3
        for bi, bname in enumerate(("cape_1", "cape_2", "cape_3")):
            cg = bpy.data.objects.new(f"{name}_{bname}_grp", None)
            collection.objects.link(cg)
            _parent_to_bone(cg, arm_obj, bname)
            w_cap = (7.4 + bi * 0.65) * PX
            panel = _beveled_box(f"{name}_{bname}_mesh", (w_cap, 4.65 * PX, 0.36 * PX),
                                 center=(0, 2.32 * PX, 0), bevel=0.004, mat=m_cape, collection=collection)
            panel.parent = cg

    # 4. Weapon sockets on right & left hands
    sockets = {}
    for side in ("R", "L"):
        sg = bpy.data.objects.new(f"{name}_socket_{side}", None)
        collection.objects.link(sg)
        _parent_to_bone(sg, arm_obj, f"hand_{side}")
        # Hand bone points along world +Y (forward), so bone local +Y = forward, +X = right, +Z = up!
        sockets[side] = sg

    return {
        "name": name,
        "armature": arm_obj,
        "face": face,
        "sockets": sockets,
        "has_cape": has_cape,
        "has_scarf": cfg["bandana"],
    }


def build_ruin_skeleton(name, tex_paths, collection):
    """Articulated ancient ruin skeleton with glowing cyan-amber eyes, 3D ribcage & bow."""
    arm_data = bpy.data.armatures.new(f"{name}_Arm")
    arm_obj = bpy.data.objects.new(f"{name}_Rig", arm_data)
    collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones

    def add_bone(bname, head, tail, parent=None, connect=False):
        b = eb.new(bname)
        b.head = Vector(head)
        b.tail = Vector(tail)
        b.roll = 0.0
        if parent is not None:
            b.parent = eb[parent]
            b.use_connect = connect
        return b

    z_hip = 12 * PX
    z_waist = 17.5 * PX
    z_neck = 24 * PX
    z_head_top = 32 * PX
    arm_x = 5.2 * PX
    leg_x = 2.0 * PX

    add_bone("root", (0, 0, 0), (0, 0, 0.25))
    add_bone("pelvis", (0, 0, z_hip), (0, 0, z_waist), "root")
    add_bone("chest", (0, 0, z_waist), (0, 0, z_neck), "pelvis", True)
    add_bone("head", (0, 0, z_neck), (0, 0, z_head_top), "chest", True)
    for side, sx in (("R", +arm_x), ("L", -arm_x)):
        z_sh = z_neck - 1.0 * PX
        z_el = z_sh - 5.6 * PX
        z_wr = z_sh - 11.2 * PX
        add_bone(f"upper_arm_{side}", (sx, 0, z_sh), (sx, 0, z_el), "chest")
        add_bone(f"forearm_{side}", (sx, 0, z_el), (sx, 0, z_wr), f"upper_arm_{side}", True)
        add_bone(f"hand_{side}", (sx, 0, z_wr), (sx, 0.14, z_wr), f"forearm_{side}", True)
    for side, sx in (("R", +leg_x), ("L", -leg_x)):
        add_bone(f"thigh_{side}", (sx, 0, z_hip), (sx, 0, 6 * PX), "pelvis")
        add_bone(f"shin_{side}", (sx, 0, 6 * PX), (sx, 0, 0.0), f"thigh_{side}", True)

    bpy.ops.object.mode_set(mode="OBJECT")
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "XYZ"

    m_bone = make_pbr_mat(f"{name}_bone", (0.78, 0.76, 0.69), roughness=0.68,
                          tex_albedo=tex_paths["bone_tex_albedo"],
                          tex_bump=tex_paths["bone_tex_bump"], bump_strength=0.22)
    m_dark = make_pbr_mat(f"{name}_dark", (0.04, 0.05, 0.07), roughness=0.9)
    m_eye = make_pbr_mat(f"{name}_gloweye", (0.35, 0.92, 1.0), roughness=0.1,
                         emission=(0.25, 0.85, 1.0), emission_strength=18.0)

    # Ribcage & Spine on chest
    cg = bpy.data.objects.new(f"{name}_chest_grp", None)
    collection.objects.link(cg)
    _parent_to_bone(cg, arm_obj, "chest")
    cg.rotation_euler = (-math.pi * 0.5, 0.0, 0.0)
    spine = _beveled_box(f"{name}_spine", (1.6 * PX, 1.8 * PX, 11.5 * PX), center=(0, -0.5 * PX, 1.0 * PX),
                         bevel=0.004, mat=m_bone, collection=collection)
    spine.parent = cg
    for rz in (1.5, 3.3, 5.1):
        rib = _beveled_box(f"{name}_rib_{rz:.1f}", (7.6 * PX, 3.6 * PX, 1.0 * PX), center=(0, 0, rz * PX),
                           bevel=0.004, mat=m_bone, collection=collection)
        rib.parent = cg

    # Pelvis bone
    pg = bpy.data.objects.new(f"{name}_pel_grp", None)
    collection.objects.link(pg)
    _parent_to_bone(pg, arm_obj, "pelvis")
    pg.rotation_euler = (-math.pi * 0.5, 0.0, 0.0)
    pel = _beveled_box(f"{name}_pelvis", (6.8 * PX, 3.2 * PX, 2.0 * PX), center=(0, 0, 1.0 * PX),
                       bevel=0.004, mat=m_bone, collection=collection)
    pel.parent = pg

    # Thin bony bendy limbs
    for side, sx in (("R", +arm_x), ("L", -arm_x)):
        _make_bendy_limb(f"{name}_arm_{side}", 2.0 * PX, 2.0 * PX, 11.4 * PX, z_neck - 0.5 * PX, sx,
                         m_bone, m_bone, arm_obj, f"upper_arm_{side}", f"forearm_{side}", collection, segs=10)
    for side, sx in (("R", +leg_x), ("L", -leg_x)):
        _make_bendy_limb(f"{name}_leg_{side}", 2.1 * PX, 2.1 * PX, 12.0 * PX, z_hip, sx,
                         m_bone, m_bone, arm_obj, f"thigh_{side}", f"shin_{side}", collection, segs=10)

    # Skull with eerie glowing eye sockets
    hg = bpy.data.objects.new(f"{name}_head_grp", None)
    collection.objects.link(hg)
    _parent_to_bone(hg, arm_obj, "head")
    hg.rotation_euler = (-math.pi * 0.5, 0.0, 0.0)
    skull = _beveled_box(f"{name}_skull", (7.8 * PX, 7.8 * PX, 7.8 * PX), center=(0, 0, 4.0 * PX),
                         bevel=0.007, mat=m_bone, collection=collection)
    skull.parent = hg
    for sx in (-1.95 * PX, +1.95 * PX):
        sock = _beveled_box(f"{name}_esock_{sx:.2f}", (2.1 * PX, 0.35 * PX, 1.65 * PX),
                            center=(sx, 3.92 * PX, 3.9 * PX), bevel=0.002, mat=m_dark, collection=collection)
        glw = _beveled_box(f"{name}_eglow_{sx:.2f}", (0.85 * PX, 0.25 * PX, 0.72 * PX),
                           center=(sx, 4.05 * PX, 3.9 * PX), bevel=0.002, mat=m_eye, collection=collection)
        sock.parent = hg
        glw.parent = hg
    jaw = _beveled_box(f"{name}_jaw", (4.6 * PX, 0.35 * PX, 1.0 * PX),
                       center=(0, 3.92 * PX, 1.6 * PX), bevel=0.002, mat=m_dark, collection=collection)
    jaw.parent = hg

    sockets = {}
    for side in ("R", "L"):
        sg = bpy.data.objects.new(f"{name}_socket_{side}", None)
        collection.objects.link(sg)
        _parent_to_bone(sg, arm_obj, f"hand_{side}")
        sockets[side] = sg

    return {"name": name, "armature": arm_obj, "sockets": sockets}
