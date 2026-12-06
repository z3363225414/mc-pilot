"""
Procedural crisp pixel-art Minecraft PBR textures (Albedo + Bump/Height + Roughness + Emission).
Generated once as sharp 64x64 / 128x128 PNGs (upscaled 4x nearest-neighbor from authentic 16x16 pixel art)
and loaded into Blender with Closest/Cubic filtering for sharp voxel beauty + cinema PBR lighting.
"""
import math
import os
import random
import struct
import zlib

import numpy as np


def _rng(seed):
    return np.random.default_rng(seed)


def _write_png(arr_u8, path):
    """Pure-stdlib PNG writer for HxWx3 (RGB) or HxWx4 (RGBA) or HxW (L) uint8 arrays."""
    if arr_u8.ndim == 2:
        h, w = arr_u8.shape
        color_type = 0
        raw = b"".join(b"\x00" + arr_u8[y].tobytes() for y in range(h))
    elif arr_u8.shape[2] == 3:
        h, w, _ = arr_u8.shape
        color_type = 2
        raw = b"".join(b"\x00" + arr_u8[y].tobytes() for y in range(h))
    else:
        h, w, _ = arr_u8.shape
        color_type = 6
        raw = b"".join(b"\x00" + arr_u8[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


def _save_px(arr, path, scale=4):
    """Save HxWxC uint8 pixel art upscaled via exact nearest-neighbor repeat so voxels stay razor sharp."""
    u8 = np.clip(arr, 0, 255).astype(np.uint8)
    if scale > 1:
        u8 = np.repeat(np.repeat(u8, scale, axis=0), scale, axis=1)
    _write_png(u8, path)
    return path


def _make_stone_brick(seed=10, mossy=False, cracked=False, dark=False):
    r = _rng(seed)
    base = np.array([76, 80, 88] if not dark else [46, 50, 58], dtype=np.float32)
    alb = np.zeros((16, 16, 3), dtype=np.float32)
    hgt = np.full((16, 16), 195.0, dtype=np.float32)
    rgh = np.full((16, 16), 175.0, dtype=np.float32)

    for y in range(16):
        for x in range(16):
            grain = r.uniform(-11, 11)
            # Subtle per-brick tone shift
            row = y // 8
            col = ((x + (8 if row == 1 else 0)) % 16) // 8
            brick_tint = ((row * 3 + col * 5) % 4 - 1.5) * 4.5
            c = base + grain + brick_tint
            # Mortar grooves
            is_mortar = (y in (0, 8)) or (row == 0 and x == 0) or (row == 1 and x == 8)
            is_bevel_hi = (y in (1, 9)) or (row == 0 and x == 1) or (row == 1 and x == 9)
            if is_mortar:
                c = base * 0.48 + r.uniform(-4, 4)
                hgt[y, x] = 55.0
                rgh[y, x] = 230.0
            elif is_bevel_hi:
                c = c + 12.0
                hgt[y, x] = 225.0
                rgh[y, x] = 148.0
            else:
                hgt[y, x] = 185.0 + r.uniform(-14, 14)
                rgh[y, x] = 165.0 + r.uniform(-18, 18)
            alb[y, x] = c

    if cracked:
        pts = [(3, 2), (4, 3), (5, 3), (6, 4), (6, 5), (7, 6), (11, 10), (12, 11), (12, 12), (13, 13), (10, 11)]
        for x, y in pts:
            alb[y, x] *= 0.38
            hgt[y, x] = 28.0
            rgh[y, x] = 240.0

    if mossy:
        for y in range(16):
            for x in range(16):
                # Grow moss mainly near mortar seams & bottom edges
                near_seam = (y in (0, 1, 7, 8, 9, 15)) or (x in (0, 1, 7, 8, 9))
                prob = 0.58 if near_seam else 0.16
                if r.random() < prob:
                    m = np.array([56, 98, 44], dtype=np.float32) + r.uniform(-12, 14, size=3)
                    alb[y, x] = alb[y, x] * 0.22 + m * 0.78
                    hgt[y, x] = 215.0 + r.uniform(-10, 18)
                    rgh[y, x] = 228.0

    return alb, hgt, rgh


def _make_chiseled_rune(seed=33):
    r = _rng(seed)
    alb = np.zeros((16, 16, 3), dtype=np.float32)
    hgt = np.full((16, 16), 190.0, dtype=np.float32)
    rgh = np.full((16, 16), 165.0, dtype=np.float32)
    emi = np.zeros((16, 16, 3), dtype=np.float32)
    base = np.array([58, 64, 76], dtype=np.float32)

    for y in range(16):
        for x in range(16):
            alb[y, x] = base + r.uniform(-8, 8)
            if x in (0, 15) or y in (0, 15):
                alb[y, x] *= 0.6
                hgt[y, x] = 90.0
            elif x in (2, 13) or y in (2, 13):
                alb[y, x] *= 0.72
                hgt[y, x] = 120.0
            # Inner ancient cyan glowing glyph
            in_ring = (4 <= x <= 11 and y in (4, 11)) or (4 <= y <= 11 and x in (4, 11))
            in_core = (6 <= x <= 9 and 6 <= y <= 9) and not (x in (6, 9) and y in (6, 9))
            if in_ring or in_core:
                alb[y, x] = np.array([45, 210, 235], dtype=np.float32)
                emi[y, x] = np.array([35, 225, 255], dtype=np.float32)
                hgt[y, x] = 80.0
                rgh[y, x] = 60.0
    return alb, hgt, rgh, emi


def _make_wood(seed=44, dark=True):
    r = _rng(seed)
    base = np.array([78, 54, 36] if dark else [142, 108, 68], dtype=np.float32)
    alb = np.zeros((16, 16, 3), dtype=np.float32)
    hgt = np.full((16, 16), 180.0, dtype=np.float32)
    rgh = np.full((16, 16), 195.0, dtype=np.float32)
    for y in range(16):
        plank_shift = ((y // 4) % 2 - 0.5) * 10.0
        for x in range(16):
            streak = math.sin(x * 0.8 + y * 2.1) * 5.0 + r.uniform(-5, 5)
            alb[y, x] = base + plank_shift + streak
            if y % 4 == 0:
                alb[y, x] *= 0.55
                hgt[y, x] = 70.0
    return alb, hgt, rgh


def _make_vine(seed=55):
    r = _rng(seed)
    rgba = np.zeros((16, 16, 4), dtype=np.float32)
    for x in range(16):
        # 3 hanging tendrils
        if x in (2, 3, 7, 8, 12, 13):
            max_y = int(r.integers(10, 16))
            for y in range(max_y):
                if r.random() < 0.86:
                    c = np.array([46, 108, 42], dtype=np.float32) + r.uniform(-12, 14, size=3)
                    rgba[y, x, :3] = c
                    rgba[y, x, 3] = 255.0
        elif r.random() < 0.25:
            for y in range(int(r.integers(4, 11))):
                if r.random() < 0.5:
                    rgba[y, x, :3] = np.array([58, 124, 48], dtype=np.float32) + r.uniform(-10, 10, size=3)
                    rgba[y, x, 3] = 255.0
    return rgba


def _make_fabric_tex(base_rgb, accent_rgb=None, pattern="plain", seed=77):
    """Crisp pixel-art clothing/skin texture (16x16)."""
    r = _rng(seed)
    alb = np.zeros((16, 16, 3), dtype=np.float32)
    hgt = np.full((16, 16), 180.0, dtype=np.float32)
    base = np.array(base_rgb, dtype=np.float32)
    for y in range(16):
        for x in range(16):
            weave = ((x + y) % 2 - 0.5) * 6.0 + r.uniform(-5, 5)
            alb[y, x] = base + weave
            hgt[y, x] = 175.0 + weave * 2.5
    if pattern == "jesse_shirt" and accent_rgb is not None:
        # Red-brown suspenders + collar + front buttons
        acc = np.array(accent_rgb, dtype=np.float32)
        for y in range(16):
            for x in (3, 4, 11, 12):
                alb[y, x] = acc + r.uniform(-6, 6)
                hgt[y, x] = 230.0
        # Neck V-collar
        for x in range(6, 10):
            alb[0, x] = np.array([218, 174, 142])
            alb[1, x] = np.array([210, 164, 132])
        # Waist dark trim
        alb[14:16, :] = np.array([56, 48, 44])
    elif pattern == "petra_tunic" and accent_rgb is not None:
        acc = np.array(accent_rgb, dtype=np.float32)
        # Diagonal adventurer leather strap + gold buckle
        for y in range(16):
            x = int(y * 0.85)
            for dx in (0, 1, 2):
                if 0 <= x + dx < 16:
                    alb[y, x + dx] = acc + r.uniform(-5, 5)
                    hgt[y, x + dx] = 225.0
        # Crimson waist sash
        alb[12:15, :] = np.array([172, 34, 38])
        alb[13, 7:9] = np.array([232, 188, 62])
    elif pattern == "steve_shirt":
        # Classic cyan-teal shirt with subtle hem tuck & v-neck
        for x in range(6, 10):
            alb[0, x] = np.array([196, 148, 118])
            alb[1, x] = np.array([186, 138, 108])
        alb[14:16, :] = np.array([32, 112, 128])
    elif pattern == "denim":
        for y in range(16):
            for x in range(16):
                alb[y, x] += (y - 8) * 1.1 + r.uniform(-6, 6)
    elif pattern == "bone":
        for y in range(16):
            for x in range(16):
                if y in (3, 7, 11) and 2 <= x <= 13:
                    alb[y, x] *= 0.62
                    hgt[y, x] = 95.0
    return alb, hgt


def generate_all_textures(tex_dir):
    os.makedirs(tex_dir, exist_ok=True)
    paths = {}

    for name, kw in [
        ("stone_bricks", dict(seed=10, mossy=False, cracked=False, dark=False)),
        ("mossy_stone", dict(seed=11, mossy=True, cracked=False, dark=False)),
        ("cracked_stone", dict(seed=12, mossy=False, cracked=True, dark=False)),
        ("deepslate", dict(seed=13, mossy=False, cracked=True, dark=True)),
    ]:
        alb, hgt, rgh = _make_stone_brick(**kw)
        paths[f"{name}_albedo"] = _save_px(alb, os.path.join(tex_dir, f"{name}_albedo.png"))
        paths[f"{name}_bump"] = _save_px(hgt, os.path.join(tex_dir, f"{name}_bump.png"))
        paths[f"{name}_rough"] = _save_px(rgh, os.path.join(tex_dir, f"{name}_rough.png"))

    alb, hgt, rgh, emi = _make_chiseled_rune(33)
    paths["rune_albedo"] = _save_px(alb, os.path.join(tex_dir, "rune_albedo.png"))
    paths["rune_bump"] = _save_px(hgt, os.path.join(tex_dir, "rune_bump.png"))
    paths["rune_rough"] = _save_px(rgh, os.path.join(tex_dir, "rune_rough.png"))
    paths["rune_emi"] = _save_px(emi, os.path.join(tex_dir, "rune_emi.png"))

    alb, hgt, rgh = _make_wood(44, dark=True)
    paths["wood_albedo"] = _save_px(alb, os.path.join(tex_dir, "wood_albedo.png"))
    paths["wood_bump"] = _save_px(hgt, os.path.join(tex_dir, "wood_bump.png"))

    vine = _make_vine(55)
    paths["vine_rgba"] = _save_px(vine, os.path.join(tex_dir, "vine_rgba.png"))

    # Character clothing textures
    for name, base, acc, pat, sd in [
        ("jesse_shirt", (222, 220, 214), (168, 42, 36), "jesse_shirt", 101),
        ("jesse_pants", (54, 68, 92), None, "denim", 102),
        ("petra_tunic", (44, 72, 82), (96, 62, 38), "petra_tunic", 103),
        ("petra_pants", (42, 40, 48), None, "denim", 104),
        ("steve_shirt", (34, 168, 184), None, "steve_shirt", 105),
        ("steve_pants", (52, 62, 134), None, "denim", 106),
        ("steve_cape", (28, 42, 84), None, "plain", 107),
        ("bone_tex", (202, 198, 184), None, "bone", 108),
    ]:
        alb, hgt = _make_fabric_tex(base, acc, pat, sd)
        paths[f"{name}_albedo"] = _save_px(alb, os.path.join(tex_dir, f"{name}_albedo.png"))
        paths[f"{name}_bump"] = _save_px(hgt, os.path.join(tex_dir, f"{name}_bump.png"))

    return paths
