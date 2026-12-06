"""
Cinema-grade Ancient Overgrown Minecraft Ruin Corridor & Sunken Temple:
- Cracked/mossy stone brick architecture with instanced micro-beveled blocks (fast & sharp)
- Shallow reflective rain puddles catching warm torchlight + cool blue moonlight
- Broken vaulted arches & skylight shafts casting creamy blue moonlight God Rays
- Elevated ambush bridge (Y=15.0, Z=3.1) for the Ruin Skeletons
- Distant glowing Ancient Runic Sanctuary Portal (Y=31.0)
- Floating golden dust motes + dynamic combat VFX (enchanted slash arc, parry sparks, debris, soul particles)
"""
import math
import random
import bpy
import bmesh
from mathutils import Vector, Euler

from rig_mc import make_pbr_mat, _set_input


def _make_block_mat(name, albedo_path, bump_path=None, rough_path=None, emi_path=None,
                    bump_strength=0.35, rough_mult=1.0, emi_strength=6.0):
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # Albedo (pixel sharp)
    img_a = nt.nodes.new("ShaderNodeTexImage")
    img_a.image = bpy.data.images.load(albedo_path, check_existing=True)
    img_a.interpolation = "Closest"
    nt.links.new(img_a.outputs["Color"], bsdf.inputs["Base Color"])

    if rough_path:
        img_r = nt.nodes.new("ShaderNodeTexImage")
        img = bpy.data.images.load(rough_path, check_existing=True)
        img.colorspace_settings.name = "Non-Color"
        img_r.image = img
        img_r.interpolation = "Closest"
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        mul.inputs[1].default_value = rough_mult
        nt.links.new(img_r.outputs["Color"], mul.inputs[0])
        nt.links.new(mul.outputs["Value"], bsdf.inputs["Roughness"])
    else:
        _set_input(bsdf, "Roughness", 0.72 * rough_mult)

    if bump_path:
        img_b = nt.nodes.new("ShaderNodeTexImage")
        img = bpy.data.images.load(bump_path, check_existing=True)
        img.colorspace_settings.name = "Non-Color"
        img_b.image = img
        img_b.interpolation = "Cubic"
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = bump_strength
        bump.inputs["Distance"].default_value = 0.03
        nt.links.new(img_b.outputs["Color"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    if emi_path:
        img_e = nt.nodes.new("ShaderNodeTexImage")
        img_e.image = bpy.data.images.load(emi_path, check_existing=True)
        img_e.interpolation = "Closest"
        nt.links.new(img_e.outputs["Color"], bsdf.inputs["Emission Color"])
        _set_input(bsdf, "Emission Strength", emi_strength)

    return mat


def _create_unit_block_mesh(name, bevel=0.014):
    """Create a single reusable 1x1x1 beveled Minecraft block mesh with crisp face UVs."""
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    if bevel > 0:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=2, affect="EDGES", clamp_overlap=True)
    bm.to_mesh(mesh)
    bm.free()
    uv_layer = mesh.uv_layers.new(name="UVMap")
    for poly in mesh.polygons:
        n = poly.normal
        ax = max(range(3), key=lambda i: abs(n[i]))
        for li in poly.loop_indices:
            co = mesh.vertices[mesh.loops[li].vertex_index].co
            if ax == 0:
                u, v = co.y + 0.5, co.z + 0.5
            elif ax == 1:
                u, v = co.x + 0.5, co.z + 0.5
            else:
                u, v = co.x + 0.5, co.y + 0.5
            uv_layer.data[li].uv = (u, 1.0 - v)
    return mesh


def _merge_blocks_by_material(block_list, mats, collection):
    """
    Merge thousands of voxel blocks into ONE clean mesh per material (massive Cycles & viewport speedup!).
    block_list: list of (mat_key, (x,y,z), (sx,sy,sz), rot_z)
    """
    grouped = {}
    for mk, pos, scl, rz in block_list:
        grouped.setdefault(mk, []).append((pos, scl, rz))

    created = {}
    for mk, items in grouped.items():
        bm = bmesh.new()
        for (x, y, z), (sx, sy, sz), rz in items:
            ret = bmesh.ops.create_cube(bm, size=1.0)
            verts = ret["verts"]
            cr, sr = math.cos(rz), math.sin(rz)
            for v in verts:
                vx, vy, vz = v.co.x * sx, v.co.y * sy, v.co.z * sz
                rx = vx * cr - vy * sr
                ry = vx * sr + vy * cr
                v.co.x = rx + x
                v.co.y = ry + y
                v.co.z = vz + z
        # Micro-bevel all outer edges for specular glint!
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=0.012, segments=1, affect="EDGES", clamp_overlap=True)
        mesh = bpy.data.meshes.new(f"Ruin_{mk}_mesh")
        bm.to_mesh(mesh)
        bm.free()

        # World-space tileable 1m box UVs -> crisp 16x16 per-block pixel grid everywhere!
        uv_layer = mesh.uv_layers.new(name="UVMap")
        for poly in mesh.polygons:
            n = poly.normal
            ax = max(range(3), key=lambda i: abs(n[i]))
            for li in poly.loop_indices:
                co = mesh.vertices[mesh.loops[li].vertex_index].co
                if ax == 0:
                    u, v = co.y, co.z
                elif ax == 1:
                    u, v = co.x, co.z
                else:
                    u, v = co.x, co.y
                uv_layer.data[li].uv = (u, v)

        obj = bpy.data.objects.new(f"Ruin_{mk}", mesh)
        collection.objects.link(obj)
        obj.data.materials.append(mats[mk])
        created[mk] = obj
    return created


def build_ruin_world(tex_paths, collection):
    """Build the entire Ancient Overgrown Ruin Corridor + Lighting + Atmosphere + VFX."""
    rng = random.Random(202612)

    mats = {
        "stone": _make_block_mat("M_StoneBrick", tex_paths["stone_bricks_albedo"],
                                 tex_paths["stone_bricks_bump"], tex_paths["stone_bricks_rough"],
                                 bump_strength=0.40, rough_mult=0.82),
        "mossy": _make_block_mat("M_MossyStone", tex_paths["mossy_stone_albedo"],
                                 tex_paths["mossy_stone_bump"], tex_paths["mossy_stone_rough"],
                                 bump_strength=0.45, rough_mult=0.92),
        "cracked": _make_block_mat("M_CrackedStone", tex_paths["cracked_stone_albedo"],
                                   tex_paths["cracked_stone_bump"], tex_paths["cracked_stone_rough"],
                                   bump_strength=0.48, rough_mult=0.85),
        "deepslate": _make_block_mat("M_Deepslate", tex_paths["deepslate_albedo"],
                                     tex_paths["deepslate_bump"], tex_paths["deepslate_rough"],
                                     bump_strength=0.42, rough_mult=0.68),
        "rune": _make_block_mat("M_RuneStone", tex_paths["rune_albedo"],
                                tex_paths["rune_bump"], tex_paths["rune_rough"],
                                emi_path=tex_paths["rune_emi"], bump_strength=0.35, emi_strength=7.5),
        "wood": _make_block_mat("M_AncientWood", tex_paths["wood_albedo"],
                                tex_paths["wood_bump"], bump_strength=0.32, rough_mult=1.0),
    }

    blocks = []

    def pick_stone(moss_prob=0.30, crack_prob=0.22):
        u = rng.random()
        if u < moss_prob:
            return "mossy"
        if u < moss_prob + crack_prob:
            return "cracked"
        return "stone"

    # 1. Floor (Y = -6 .. 35, X = -6 .. 6) with shallow puddle depressions!
    puddle_zones = [
        (-0.8, 3.0, 2.2),
        (1.0, 7.5, 2.4),
        (-0.4, 12.2, 2.6),
        (0.6, 18.8, 2.5),
        (0.0, 24.5, 2.8),
    ]
    for y in range(-6, 36):
        for x in range(-6, 7):
            # Subtle recessed stone in puddle zones so glossy water plane shows cleanly
            in_puddle = any(((x - px) ** 2 + (y - py) ** 2) < (pr ** 2) for px, py, pr in puddle_zones)
            if in_puddle:
                dz = -0.055
                mk = "deepslate" if rng.random() < 0.65 else "mossy"
            else:
                dz = rng.uniform(-0.018, 0.018)
                # Center ceremonial path has dark deepslate border trims
                if abs(x) == 2:
                    mk = "deepslate"
                else:
                    mk = pick_stone(moss_prob=0.34 if abs(x) >= 3 else 0.18, crack_prob=0.26)
            blocks.append((mk, (x, y, -0.5 + dz), (1.0, 1.0, 1.0), 0.0))

    # Glossy shallow rainwater puddle sheet (reflects orange torch + cyan moonlight + diamond sword!)
    p_mesh = bpy.data.meshes.new("WaterPuddles_mesh")
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=1.0)
    for v in bm.verts:
        v.co.x *= 5.5
        v.co.y = (v.co.y + 1.0) * 19.0 - 4.0
        v.co.z = -0.012
    bm.to_mesh(p_mesh)
    bm.free()
    p_obj = bpy.data.objects.new("WaterPuddles", p_mesh)
    collection.objects.link(p_obj)
    mat_water = bpy.data.materials.new("M_PuddleWater")
    mat_water.use_nodes = True
    nt = mat_water.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    _set_input(bsdf, "Base Color", (0.03, 0.05, 0.08, 1.0))
    _set_input(bsdf, "Roughness", 0.035)
    _set_input(bsdf, "IOR", 1.333)
    _set_input(bsdf, "Coat Weight", 1.0)
    _set_input(bsdf, "Coat Roughness", 0.02)
    # Subtle micro-ripple bump on water
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 9.0
    noise.inputs["Detail"].default_value = 3.0
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.028
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    p_obj.data.materials.append(mat_water)

    # 2. Grand Side Walls & Fluted Stone Pillars + Vaulted Arches (every 4m)
    for y in range(-5, 35):
        for sx in (-6, 6):
            for z in range(0, 9):
                if z == 0 or z == 8:
                    mk = "deepslate"
                else:
                    mk = pick_stone(moss_prob=0.35 if z <= 3 else 0.22)
                blocks.append((mk, (sx, y, z + 0.5), (1.0, 1.0, 1.0), 0.0))
        # Broken ceiling beams (leave deliberate skylight slits at Y=2..4, 8..10, 14..16, 21..23 for moonlight God Rays!)
        is_skylight = (2 <= y <= 4) or (8 <= y <= 10) or (14 <= y <= 16) or (21 <= y <= 23)
        if not is_skylight:
            for x in range(-5, 6):
                if abs(x) <= 2 and rng.random() < 0.14:
                    continue  # weathered roof holes
                blocks.append((pick_stone(0.20, 0.30), (x, y, 8.5), (1.0, 1.0, 1.0), 0.0))

    # Grand Pillars & Vaulted Arches every 4 meters
    arch_ys = [-2, 2, 6, 10, 14, 18, 22, 26, 30]
    for ay in arch_ys:
        for sx in (-4, 4):
            # Plinth base
            blocks.append(("deepslate", (sx, ay, 0.5), (1.28, 1.28, 1.0), 0.0))
            for z in range(1, 7):
                mk = "rune" if (z == 3 and ay in (6, 14, 22, 30)) else pick_stone(0.32, 0.22)
                blocks.append((mk, (sx, ay, z + 0.5), (1.05, 1.05, 1.0), 0.0))
            # Pillar capital
            blocks.append(("deepslate", (sx, ay, 7.5), (1.25, 1.25, 1.0), 0.0))
        # Vaulted stone arch span across ceiling (leave slight jagged decay on a few)
        for ax in range(-3, 4):
            az = 7.6 + (0.6 if abs(ax) <= 1 else 0.2)
            if ay == 10 and ax == 0:
                continue  # broken opening where Steve drops down!!
            blocks.append(("deepslate" if abs(ax) == 3 else pick_stone(0.25, 0.28),
                           (ax, ay, az), (1.0, 1.05, 0.9), 0.0))

    # 3. Elevated Ambush Bridge / Broken Ledge at Y = 15.0, Z = 3.0 (Skeleton sniper perch!)
    for bx in range(-5, 6):
        for by in (14, 15, 16):
            # Bridge deck at Z = 2.5..3.0
            mk = "deepslate" if by == 14 else pick_stone(0.35, 0.30)
            blocks.append((mk, (bx, by, 2.75), (1.0, 1.0, 0.55), 0.0))
            # Supporting side corbels
            if abs(bx) >= 3 and by == 15:
                for z in (0.5, 1.5, 2.1):
                    blocks.append((pick_stone(0.4, 0.2), (bx, by, z), (1.0, 1.0, 1.0), 0.0))
        # Low jagged stone parapet blocks on front edge (Y=14)
        if bx in (-3, -2, 2, 3):
            blocks.append((pick_stone(0.35, 0.35), (bx, 14.0, 3.35), (0.95, 0.65, 0.72), 0.0))

    # Scattered fallen rubble blocks along walls for organic lived-in ruin feel
    rubble_spots = [
        (-3.2, 1.5, 0.35), (3.4, 4.2, 0.38), (-3.5, 7.8, 0.42), (3.1, 11.4, 0.32),
        (-2.8, 12.6, 0.28), (3.6, 17.5, 0.44), (-3.3, 20.5, 0.36),
    ]
    for rx, ry, rs in rubble_spots:
        blocks.append((pick_stone(0.55, 0.3), (rx, ry, rs * 0.5), (rs, rs * 1.1, rs), rng.uniform(0, 1.5)))

    # 4. Distant Ancient Glowing Sanctuary Portal at Y = 31.5 (cinematic final shot payoff!)
    for px in (-2, 2):
        for pz in range(0, 6):
            blocks.append(("deepslate", (px, 31.5, pz + 0.5), (1.05, 1.05, 1.0), 0.0))
    for px in range(-2, 3):
        blocks.append(("rune" if abs(px) <= 1 else "deepslate", (px, 31.5, 6.2), (1.05, 1.05, 1.0), 0.0))
    # Back wall behind sanctuary
    for x in range(-6, 7):
        for z in range(0, 9):
            blocks.append(("deepslate", (x, 34.5, z + 0.5), (1.0, 1.0, 1.0), 0.0))

    # 4b. Grand Ruined Entrance Gatehouse at Y = -5.5 (rich background when camera looks -Y!)
    for x in range(-6, 7):
        for z in range(0, 9):
            # Leave a dramatic ruined Gothic doorway opening in center (|x| <= 2, z <= 4)
            if abs(x) <= 2 and z <= 4 and not (abs(x) == 2 and z == 4):
                continue
            mk = "rune" if (abs(x) == 3 and z == 3) else ("deepslate" if abs(x) == 3 else pick_stone(0.38, 0.28))
            blocks.append((mk, (x, -5.5, z + 0.5), (1.0, 1.0, 1.0), 0.0))
    # Outer ruined courtyard pillars behind the gate (Y = -9) for deep silhouette!
    for gx in (-4, -2, 2, 4):
        for z in range(0, 6):
            blocks.append((pick_stone(0.45, 0.3), (gx, -9.0, z + 0.5), (1.0, 1.0, 1.0), 0.0))

    _merge_blocks_by_material(blocks, mats, collection)

    # Glowing Sanctuary Portal Energy Membrane (rich swirling mystical cyan-teal, never blown-out white!)
    pm = bpy.data.meshes.new("AncientPortal_mesh")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= 3.1
        v.co.y = v.co.y * 0.14 + 31.5
        v.co.z = (v.co.z + 0.5) * 5.6 + 0.1
    bm.to_mesh(pm)
    bm.free()
    portal_obj = bpy.data.objects.new("AncientPortal", pm)
    collection.objects.link(portal_obj)
    m_portal = bpy.data.materials.new("M_PortalGlow")
    m_portal.use_nodes = True
    pnt = m_portal.node_tree
    pnt.nodes.clear()
    pout = pnt.nodes.new("ShaderNodeOutputMaterial")
    pemi = pnt.nodes.new("ShaderNodeEmission")
    pnoise = pnt.nodes.new("ShaderNodeTexNoise")
    pnoise.inputs["Scale"].default_value = 3.2
    pnoise.inputs["Detail"].default_value = 4.0
    pramp = pnt.nodes.new("ShaderNodeValToRGB")
    pramp.color_ramp.elements[0].position = 0.25
    pramp.color_ramp.elements[0].color = (0.04, 0.28, 0.58, 1.0)
    pramp.color_ramp.elements[1].position = 0.78
    pramp.color_ramp.elements[1].color = (0.18, 0.85, 1.0, 1.0)
    pemi.inputs["Strength"].default_value = 4.2
    pnt.links.new(pnoise.outputs["Fac"], pramp.inputs["Fac"])
    pnt.links.new(pramp.outputs["Color"], pemi.inputs["Color"])
    pnt.links.new(pemi.outputs["Emission"], pout.inputs["Surface"])
    portal_obj.data.materials.append(m_portal)
    p_lt = bpy.data.lights.new("Portal_Light", type="AREA")
    p_lt.color = (0.20, 0.78, 1.0)
    p_lt.energy = 620.0
    p_lt.size = 3.2
    p_lo = bpy.data.objects.new("Portal_Light", p_lt)
    p_lo.location = (0, 30.8, 3.0)
    p_lo.rotation_euler = (math.pi * 0.5, 0, 0)  # points -Y down corridor!
    collection.objects.link(p_lo)

    # 5. Hanging Vines (alpha-clipped pixel art planes draped from arches & bridge)
    m_vine = bpy.data.materials.new("M_Vine")
    m_vine.use_nodes = True
    nt = m_vine.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    img_v = nt.nodes.new("ShaderNodeTexImage")
    img_v.image = bpy.data.images.load(tex_paths["vine_rgba"], check_existing=True)
    img_v.interpolation = "Closest"
    nt.links.new(img_v.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(img_v.outputs["Alpha"], bsdf.inputs["Alpha"])
    _set_input(bsdf, "Roughness", 0.82)

    vine_locs = [
        (-3.2, 2.0, 6.4, 1.8), (3.1, 6.0, 6.2, 2.1), (-2.6, 10.0, 6.8, 2.4),
        (2.8, 13.8, 2.3, 1.5), (-1.9, 13.8, 2.4, 1.3), (3.3, 18.0, 6.1, 2.2), (-3.1, 22.0, 6.5, 2.0),
    ]
    for vi, (vx, vy, vz, vh) in enumerate(vine_locs):
        vm = bpy.data.meshes.new(f"Vine_{vi}_mesh")
        bm = bmesh.new()
        bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=0.65)
        for v in bm.verts:
            v.co = Vector((v.co.x * 1.1, 0.0, v.co.y * vh))
        bm.to_mesh(vm)
        bm.free()
        uv = vm.uv_layers.new(name="UVMap")
        for poly in vm.polygons:
            for li, (u, w) in zip(poly.loop_indices, [(0, 0), (1, 0), (1, 1), (0, 1)]):
                uv.data[li].uv = (u, w)
        vo = bpy.data.objects.new(f"Vine_{vi}", vm)
        vo.location = (vx, vy, vz)
        collection.objects.link(vo)
        vo.data.materials.append(m_vine)

    # 6. Wall Braziers (subtle warm amber accent lights on distant pillars for rich depth)
    m_braz = make_pbr_mat("M_BrazierFlame", (1.0, 0.65, 0.18), roughness=0.2,
                          emission=(1.0, 0.58, 0.14), emission_strength=18.0)
    for bi, (bx, by) in enumerate([(-3.35, 6.0), (3.35, 18.0), (-3.35, 26.0)]):
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=0.22)
        m = bpy.data.meshes.new(f"Brazier_{bi}_mesh")
        bm.to_mesh(m)
        bm.free()
        bo = bpy.data.objects.new(f"Brazier_{bi}", m)
        bo.location = (bx, by, 3.0)
        collection.objects.link(bo)
        bo.data.materials.append(m_braz)
        bl = bpy.data.lights.new(f"BrazierPt_{bi}", type="POINT")
        bl.color = (1.0, 0.52, 0.16)
        bl.energy = 65.0
        bl.shadow_soft_size = 0.25
        blo = bpy.data.objects.new(f"BrazierPt_{bi}", bl)
        blo.location = (bx * 0.92, by, 3.15)
        collection.objects.link(blo)

    # 7. Cinema Moonlight Spots pouring through broken skylights (cool blue teal contrast!)
    moon_spots = [
        ("Moon_Walk", (-2.2, 3.0, 11.2), (0.5, 4.2, 0.0), 4200.0, 38.0),
        ("Moon_SteveDrop", (-1.8, 9.2, 11.5), (0.0, 10.6, 0.0), 6800.0, 32.0),
        ("Moon_Bridge", (-2.0, 14.5, 11.5), (0.3, 15.2, 3.2), 5200.0, 36.0),
        ("Moon_Deep", (-1.5, 22.5, 11.5), (0.0, 23.0, 0.0), 3800.0, 42.0),
    ]
    for mname, loc, tgt, energy, spot_deg in moon_spots:
        ld = bpy.data.lights.new(mname, type="SPOT")
        ld.color = (0.46, 0.72, 1.0)
        ld.energy = energy
        ld.spot_size = math.radians(spot_deg)
        ld.spot_blend = 0.42
        ld.shadow_soft_size = 0.45
        lo = bpy.data.objects.new(mname, ld)
        lo.location = Vector(loc)
        direction = Vector(tgt) - Vector(loc)
        lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        collection.objects.link(lo)

    # Subtle ambient cold night sky fill (keeps dark stone readable without killing drama!)
    world = bpy.context.scene.world
    if world is None:
        world = bpy.data.worlds.new("RuinWorld")
        bpy.context.scene.world = world
    world.use_nodes = True
    wnt = world.node_tree
    wnt.nodes.clear()
    wout = wnt.nodes.new("ShaderNodeOutputWorld")
    wbg = wnt.nodes.new("ShaderNodeBackground")
    wbg.inputs["Color"].default_value = (0.018, 0.032, 0.062, 1.0)
    wbg.inputs["Strength"].default_value = 0.75
    wnt.links.new(wbg.outputs["Background"], wout.inputs["Surface"])

    # Clean dramatic lighting via directional moonlight spots + Cycles Mist Pass depth haze (zero cone edges!)

    # 8. Floating Golden Dust Motes drifting through moonlight shafts
    m_dust = make_pbr_mat("M_DustMote", (1.0, 0.88, 0.62), roughness=0.2,
                          emission=(1.0, 0.84, 0.54), emission_strength=4.5)
    dust_objs = []
    for di in range(42):
        dm = bpy.data.meshes.new(f"Dust_{di}_mesh")
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=rng.uniform(0.014, 0.026))
        bm.to_mesh(dm)
        bm.free()
        do = bpy.data.objects.new(f"Dust_{di}", dm)
        do.location = (rng.uniform(-3.0, 3.0), rng.uniform(0.5, 24.0), rng.uniform(0.6, 5.2))
        collection.objects.link(do)
        do.data.materials.append(m_dust)
        dust_objs.append(do)

    # 9. Dynamic Combat VFX Objects (animated in animate_pilot.py)
    vfx = {"dust": dust_objs, "portal": portal_obj}

    # 9a. Steve's Enchanted Diamond Crescent Slash Ribbon (3D glowing arc!)
    sm = bpy.data.meshes.new("SlashArc_mesh")
    bm = bmesh.new()
    segs = 28
    r_in, r_out = 0.85, 2.05
    prev_pair = None
    for i in range(segs + 1):
        u = i / segs
        ang = math.radians(-105 + 215 * u)
        # Taper thickness cleanly at head & tail
        taper = math.sin(math.pi * u) ** 0.55
        ri = r_out - (r_out - r_in) * taper
        v_in = bm.verts.new((math.sin(ang) * ri, math.cos(ang) * ri, 0.0))
        v_out = bm.verts.new((math.sin(ang) * r_out, math.cos(ang) * r_out, 0.06 * taper))
        if prev_pair is not None:
            bm.faces.new((prev_pair[0], prev_pair[1], v_out, v_in))
        prev_pair = (v_in, v_out)
    bm.to_mesh(sm)
    bm.free()
    slash_obj = bpy.data.objects.new("EnchantedSlashArc", sm)
    slash_obj.location = (0, 0, -50)  # parked out of view until slash
    collection.objects.link(slash_obj)
    m_slash = bpy.data.materials.new("M_EnchantedSlash")
    m_slash.use_nodes = True
    snt = m_slash.node_tree
    snt.nodes.clear()
    sout = snt.nodes.new("ShaderNodeOutputMaterial")
    mixs = snt.nodes.new("ShaderNodeMixShader")
    trans = snt.nodes.new("ShaderNodeBsdfTransparent")
    emis = snt.nodes.new("ShaderNodeEmission")
    emis.inputs["Color"].default_value = (0.10, 0.72, 1.0, 1.0)
    emis.inputs["Strength"].default_value = 9.0
    mixs.inputs["Fac"].default_value = 0.68
    snt.links.new(trans.outputs["BSDF"], mixs.inputs[1])
    snt.links.new(emis.outputs["Emission"], mixs.inputs[2])
    snt.links.new(mixs.outputs["Shader"], sout.inputs["Surface"])
    slash_obj.data.materials.append(m_slash)
    vfx["slash_arc"] = slash_obj
    vfx["slash_mix"] = mixs.inputs["Fac"]

    # 9b. Landing Shockwave Ring (translucent energy/dust impact wave under Steve's superhero landing)
    rm = bpy.data.meshes.new("ShockRing_mesh")
    bm = bmesh.new()
    segs = 32
    prev = None
    for i in range(segs + 1):
        a = 2.0 * math.pi * (i / segs)
        v1 = bm.verts.new((math.cos(a) * 0.68, math.sin(a) * 0.68, 0.04))
        v2 = bm.verts.new((math.cos(a) * 1.00, math.sin(a) * 1.00, 0.08))
        if prev is not None:
            bm.faces.new((prev[0], prev[1], v2, v1))
        prev = (v1, v2)
    bm.to_mesh(rm)
    bm.free()
    ring_obj = bpy.data.objects.new("LandingShockRing", rm)
    ring_obj.location = (0, 0, -50)
    collection.objects.link(ring_obj)
    m_ring = bpy.data.materials.new("M_ShockRing")
    m_ring.use_nodes = True
    rnt = m_ring.node_tree
    rnt.nodes.clear()
    rout = rnt.nodes.new("ShaderNodeOutputMaterial")
    rmix = rnt.nodes.new("ShaderNodeMixShader")
    rtr = rnt.nodes.new("ShaderNodeBsdfTransparent")
    remi = rnt.nodes.new("ShaderNodeEmission")
    remi.inputs["Color"].default_value = (0.28, 0.76, 1.0, 1.0)
    remi.inputs["Strength"].default_value = 3.2
    rmix.inputs["Fac"].default_value = 0.45
    rnt.links.new(rtr.outputs["BSDF"], rmix.inputs[1])
    rnt.links.new(remi.outputs["Emission"], rmix.inputs[2])
    rnt.links.new(rmix.outputs["Shader"], rout.inputs["Surface"])
    ring_obj.data.materials.append(m_ring)
    vfx["shock_ring"] = ring_obj

    # 9c. Parry Sparks & Shatter Debris Cubes (animated parabolically!)
    m_spark = make_pbr_mat("M_ParrySpark", (1.0, 0.82, 0.25), roughness=0.1,
                           emission=(1.0, 0.72, 0.16), emission_strength=35.0)
    m_soul = make_pbr_mat("M_SoulSpark", (0.30, 0.92, 1.0), roughness=0.1,
                          emission=(0.25, 0.88, 1.0), emission_strength=26.0)
    m_deb_stone = mats["cracked"]
    m_deb_bone = make_pbr_mat("M_DebrisBone", (0.82, 0.80, 0.72), roughness=0.65)

    def make_particle_pool(prefix, count, size, mat):
        pool = []
        for i in range(count):
            pm = bpy.data.meshes.new(f"{prefix}_{i}_mesh")
            bm = bmesh.new()
            bmesh.ops.create_cube(bm, size=size * rng.uniform(0.7, 1.35))
            bm.to_mesh(pm)
            bm.free()
            po = bpy.data.objects.new(f"{prefix}_{i}", pm)
            po.location = (0, 0, -50)
            collection.objects.link(po)
            po.data.materials.append(mat)
            pool.append(po)
        return pool

    vfx["parry_sparks"] = make_particle_pool("ParrySpark", 18, 0.045, m_spark)
    vfx["slash_sparks"] = make_particle_pool("SlashSpark", 22, 0.055, m_soul)
    vfx["stone_debris"] = make_particle_pool("StoneDebris", 18, 0.16, m_deb_stone)
    vfx["bone_debris"] = make_particle_pool("BoneDebris", 14, 0.12, m_deb_bone)

    return vfx
