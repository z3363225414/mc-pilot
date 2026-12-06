#!/usr/bin/env python3
"""
Generate multi-character dialogue (edge-tts), lip-sync envelopes (60fps),
cinematic Foley SFX, orchestral adventure score, master audio mix, and subtitles
for the 20-second Minecraft 3D Blender Pilot.
"""
import asyncio
import json
import math
import os
import subprocess
import sys

import edge_tts
import numpy as np
import soundfile as sf
from scipy import signal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUDIO_DIR = os.path.join(ROOT, "audio")
os.makedirs(AUDIO_DIR, exist_ok=True)

FFMPEG = r"C:\ffmpeg\ffmpeg-master-latest-win64-gpl\bin\ffmpeg.exe"
if not os.path.exists(FFMPEG):
    FFMPEG = "ffmpeg"

SR = 48000
FPS = 60
DURATION = 20.0
N_SAMPLES = int(SR * DURATION)

# Character dialogue script (zero narration — pure character acting)
DIALOGUE = [
    {
        "id": "jesse_1",
        "char": "jesse",
        "name": "杰西",
        "voice": "zh-CN-YunxiNeural",
        "rate": "-8%",
        "pitch": "+2Hz",
        "text": "这里……安静得有点不对劲。",
        "start": 1.15,
        "pan": -0.18,
        "gain": 1.05,
    },
    {
        "id": "petra_1",
        "char": "petra",
        "name": "佩特拉",
        "voice": "zh-CN-XiaoyiNeural",
        "rate": "+2%",
        "pitch": "-3Hz",
        "text": "别放松！前面高台上有东西！",
        "start": 4.45,
        "pan": 0.16,
        "gain": 1.05,
    },
    {
        "id": "steve_1",
        "char": "steve",
        "name": "史蒂夫",
        "voice": "zh-CN-YunjianNeural",
        "rate": "-10%",
        "pitch": "-4Hz",
        "text": "还好赶上了。跟紧我！",
        "start": 15.55,
        "pan": 0.0,
        "gain": 1.12,
    },
]


async def synth_dialogue():
    meta = []
    for line in DIALOGUE:
        mp3_path = os.path.join(AUDIO_DIR, f"{line['id']}.mp3")
        wav_path = os.path.join(AUDIO_DIR, f"{line['id']}.wav")
        proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY") or None
        comm = edge_tts.Communicate(
            line["text"],
            voice=line["voice"],
            rate=line["rate"],
            pitch=line["pitch"],
            proxy=proxy,
        )
        await comm.save(mp3_path)
        subprocess.run(
            [FFMPEG, "-y", "-i", mp3_path, "-ar", str(SR), "-ac", "1", wav_path],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        os.remove(mp3_path)
        data, _ = sf.read(wav_path, dtype="float32")
        # Trim leading/trailing silence tightly
        env = np.abs(data)
        idx = np.where(env > 0.008)[0]
        if len(idx) > 0:
            i0 = max(0, idx[0] - int(0.03 * SR))
            i1 = min(len(data), idx[-1] + int(0.06 * SR))
            data = data[i0:i1]
        # Normalize peak to 0.88
        pk = np.max(np.abs(data)) + 1e-9
        data = data / pk * 0.88
        sf.write(wav_path, data, SR)
        dur = len(data) / SR
        entry = dict(line)
        entry["duration"] = round(dur, 4)
        entry["end"] = round(line["start"] + dur, 4)
        entry["wav"] = wav_path
        meta.append(entry)
        print(f"[TTS] {line['id']} ({line['name']}): {line['start']:.2f}s -> {entry['end']:.2f}s ({dur:.2f}s)")
    return meta


def make_reverb_ir(rt60=1.25, predelay=0.018):
    """Natural ancient stone temple hall impulse response."""
    rng = np.random.default_rng(42)
    n = int(SR * rt60 * 1.4)
    t = np.arange(n) / SR
    ir_l = rng.standard_normal(n).astype(np.float32)
    ir_r = rng.standard_normal(n).astype(np.float32)
    decay = np.exp(-6.91 * t / rt60).astype(np.float32)
    ir_l *= decay
    ir_r *= decay
    # Early reflections of stone pillars
    for dt_ms, g, p in [(18, 0.45, -0.4), (31, 0.35, 0.5), (49, 0.28, -0.3), (73, 0.22, 0.35)]:
        k = int(dt_ms * 0.001 * SR)
        if k < n:
            ir_l[k] += g * (1.0 - p * 0.4)
            ir_r[k] += g * (1.0 + p * 0.4)
    # Darken tail like mossy stone
    b, a = signal.butter(2, 2600 / (SR / 2), btype="low")
    ir_l = signal.lfilter(b, a, ir_l)
    ir_r = signal.lfilter(b, a, ir_r)
    pd = int(predelay * SR)
    ir_l = np.concatenate([np.zeros(pd, dtype=np.float32), ir_l])
    ir_r = np.concatenate([np.zeros(pd, dtype=np.float32), ir_r])
    norm = np.sqrt(np.sum(ir_l**2) + np.sum(ir_r**2)) + 1e-9
    return ir_l / norm, ir_r / norm


def add_stereo(buf, sig, start_s, gain=1.0, pan=0.0):
    """Mix mono or stereo signal into stereo buffer [N, 2]."""
    i0 = int(round(start_s * SR))
    if i0 >= len(buf) or i0 + len(sig) <= 0:
        return
    s0 = max(0, -i0)
    d0 = max(0, i0)
    length = min(len(sig) - s0, len(buf) - d0)
    if length <= 0:
        return
    if sig.ndim == 1:
        ang = (pan + 1.0) * math.pi * 0.25
        gl = math.cos(ang) * gain
        gr = math.sin(ang) * gain
        buf[d0:d0 + length, 0] += sig[s0:s0 + length] * gl
        buf[d0:d0 + length, 1] += sig[s0:s0 + length] * gr
    else:
        buf[d0:d0 + length] += sig[s0:s0 + length] * gain


def bp(x, lo, hi, order=2):
    b, a = signal.butter(order, [max(20, lo) / (SR / 2), min(SR / 2 - 200, hi) / (SR / 2)], btype="band")
    return signal.lfilter(b, a, x).astype(np.float32)


def lp(x, fc, order=2):
    b, a = signal.butter(order, min(SR / 2 - 200, fc) / (SR / 2), btype="low")
    return signal.lfilter(b, a, x).astype(np.float32)


def hp(x, fc, order=2):
    b, a = signal.butter(order, max(20, fc) / (SR / 2), btype="high")
    return signal.lfilter(b, a, x).astype(np.float32)


def sfx_footstep(rng, heavy=False):
    """Stone slab footstep: heel impact + gravel scuff."""
    n = int(0.18 * SR)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n).astype(np.float32)
    thud_f = 75.0 if heavy else 110.0
    thud = np.sin(2 * math.pi * thud_f * np.exp(-18 * t) * t) * np.exp(-32 * t)
    gravel = bp(noise, 900, 4200) * np.exp(-28 * t) * (1.0 + 0.5 * np.sin(2 * math.pi * 45 * t))
    scuff = bp(noise, 2200, 6500) * np.exp(-42 * np.maximum(0, t - 0.02)) * (t > 0.015)
    out = thud * (0.75 if heavy else 0.45) + gravel * 0.45 + scuff * 0.25
    return out.astype(np.float32)


def sfx_sword_unsheath(rng, enchanted=False):
    """Authentic metallic scrape + resonant steel ring."""
    dur = 0.65 if enchanted else 0.48
    n = int(dur * SR)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n).astype(np.float32)
    # Sliding metal scrape with rising pitch filter
    scrape = bp(noise, 1800, 7500) * np.exp(-4.5 * t) * (1.0 - np.exp(-60 * t))
    # Modal steel resonances
    freqs = [1420, 2180, 3290, 4870, 6120] if not enchanted else [1180, 1770, 2650, 3980, 5420, 7200]
    ring = np.zeros(n, dtype=np.float32)
    for idx, f in enumerate(freqs):
        decay = 4.2 + idx * 1.4
        ring += np.sin(2 * math.pi * (f + 12 * np.sin(2 * math.pi * 6 * t)) * t) * np.exp(-decay * t) * (0.35 / (idx + 1))
    out = scrape * 0.5 + ring * 0.85
    if enchanted:
        # Crystalline ethereal chime tail
        chime = (
            np.sin(2 * math.pi * 1046.5 * t) * 0.25
            + np.sin(2 * math.pi * 1568.0 * t) * 0.20
            + np.sin(2 * math.pi * 2093.0 * t) * 0.14
        ) * np.exp(-3.2 * t) * (1.0 - np.exp(-25 * t))
        out += chime.astype(np.float32)
    return out.astype(np.float32)


def sfx_bone_rattle(rng):
    """Dry hollow skeleton bone clatter."""
    n = int(0.55 * SR)
    out = np.zeros(n, dtype=np.float32)
    clicks = [0.0, 0.07, 0.13, 0.24, 0.31, 0.40]
    for c in clicks:
        i0 = int(c * SR)
        m = int(0.055 * SR)
        t = np.arange(m) / SR
        f1 = rng.uniform(750, 1250)
        f2 = f1 * rng.uniform(1.6, 2.2)
        click = (
            np.sin(2 * math.pi * f1 * t) * 0.6
            + np.sin(2 * math.pi * f2 * t) * 0.4
            + bp(rng.standard_normal(m).astype(np.float32), 1200, 4500) * 0.35
        ) * np.exp(-85 * t)
        if i0 + m < n:
            out[i0:i0 + m] += click * rng.uniform(0.6, 1.0)
    return out


def sfx_bow_draw(rng):
    """Taut wooden bow creak + string stretch."""
    n = int(0.95 * SR)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n).astype(np.float32)
    # Wood creak impulses accelerating in frequency
    phase = 2 * math.pi * (55 * t + 38 * t**2)
    creak = np.tanh(np.sin(phase) * 3.0) * bp(noise, 300, 1400) * 0.5
    tension = np.sin(2 * math.pi * (180 + 140 * t) * t) * 0.15
    env = np.sin(math.pi * np.clip(t / 0.95, 0, 1)) ** 0.7
    return ((creak + tension) * env).astype(np.float32)


def sfx_arrow_whoosh(rng, fast=False):
    """Bow string twang + Doppler arrow whoosh."""
    dur = 0.50 if fast else 0.62
    n = int(dur * SR)
    t = np.arange(n) / SR
    # String twang
    twang = np.sin(2 * math.pi * (145 * np.exp(-4 * t) + 90) * t) * np.exp(-26 * t) * 0.65
    # Doppler whoosh
    noise = rng.standard_normal(n).astype(np.float32)
    env = np.exp(-((t - dur * 0.42) / (0.11 if fast else 0.14)) ** 2)
    whoosh = bp(noise, 700, 3800) * env * 0.9 + bp(noise, 2400, 7200) * env * 0.45
    return (twang + whoosh).astype(np.float32)


def sfx_steel_parry(rng):
    """Heavy sword-on-arrow/steel clash + spark hiss."""
    n = int(0.75 * SR)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n).astype(np.float32)
    impact = lp(noise, 450) * np.exp(-48 * t) * 0.9
    sparks = hp(noise, 4500) * np.exp(-14 * t) * 0.55
    modes = [1120, 1890, 2740, 4120, 5830]
    clang = np.zeros(n, dtype=np.float32)
    for i, f in enumerate(modes):
        clang += np.sin(2 * math.pi * f * t) * np.exp(-(6.5 + i * 2.1) * t) * (0.5 / (i + 1))
    return (impact + clang + sparks).astype(np.float32)


def sfx_heavy_landing(rng):
    """Heroic superhero landing on ancient stone floor."""
    n = int(1.1 * SR)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n).astype(np.float32)
    sub = np.sin(2 * math.pi * (95 * np.exp(-9 * t) + 36) * t) * np.exp(-5.5 * t) * 1.15
    crack = bp(noise, 250, 2600) * np.exp(-22 * t) * 0.85
    gravel = bp(noise, 1400, 6200) * np.exp(-6.0 * np.maximum(0, t - 0.05)) * (t > 0.04) * 0.45
    return (sub + crack + gravel).astype(np.float32)


def sfx_hero_slash_and_shatter(rng):
    """Bullet-time bass drop + enchanted blade sweep + skeleton/stone shatter."""
    n = int(2.2 * SR)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n).astype(np.float32)
    # 0.0 - 0.55s: heavy sweeping wind & blade resonance
    sweep_env = np.exp(-((t - 0.25) / 0.18) ** 2)
    sweep = bp(noise, 400, 3200) * sweep_env * 0.95
    blade_hum = (
        np.sin(2 * math.pi * (420 + 260 * np.exp(-5 * t)) * t) * 0.35
        + np.sin(2 * math.pi * (1260 + 520 * np.exp(-6 * t)) * t) * 0.25
    ) * sweep_env
    # 0.28s: bullet-time cinema sub-drop
    td = np.maximum(0, t - 0.28)
    drop = np.sin(2 * math.pi * (110 * np.exp(-2.8 * td) + 34) * td) * np.exp(-2.2 * td) * (t >= 0.28) * 1.1
    # 0.48s: clean crystal slash + stone/bone shatter cascade
    ts = np.maximum(0, t - 0.46)
    shatter = (
        bp(noise, 800, 5600) * np.exp(-10 * ts) * 0.8
        + np.sin(2 * math.pi * 2349 * ts) * np.exp(-7 * ts) * 0.28
        + np.sin(2 * math.pi * 3520 * ts) * np.exp(-9 * ts) * 0.20
    ) * (t >= 0.46)
    # Debris tumbling clicks 0.65s - 1.6s
    debris = np.zeros(n, dtype=np.float32)
    for _ in range(18):
        dt = rng.uniform(0.55, 1.55)
        i0 = int(dt * SR)
        m = int(0.06 * SR)
        tt = np.arange(m) / SR
        c = bp(rng.standard_normal(m).astype(np.float32), 600, 3800) * np.exp(-65 * tt)
        if i0 + m < n:
            debris[i0:i0 + m] += c * rng.uniform(0.15, 0.45)
    return (sweep + blade_hum + drop + shatter + debris).astype(np.float32)


def make_ruin_ambience(rng):
    """Dark temple wind + warm torch crackle bed (20s stereo)."""
    n = N_SAMPLES
    t = np.arange(n) / SR
    n_l = rng.standard_normal(n).astype(np.float32)
    n_r = rng.standard_normal(n).astype(np.float32)
    # Cavern wind
    mod = 0.65 + 0.35 * np.sin(2 * math.pi * 0.13 * t)
    wind_l = bp(n_l, 70, 320) * mod * 0.08
    wind_r = bp(n_r, 85, 360) * (1.1 - 0.3 * mod) * 0.08
    # Subtle torch fire crackle
    fire_l = np.zeros(n, dtype=np.float32)
    fire_r = np.zeros(n, dtype=np.float32)
    for _ in range(140):
        pos = rng.integers(0, n - 400)
        m = rng.integers(80, 320)
        tt = np.arange(m) / SR
        pop = hp(rng.standard_normal(m).astype(np.float32), 2800) * np.exp(-90 * tt) * rng.uniform(0.03, 0.11)
        pan = rng.uniform(-0.35, 0.15)
        fire_l[pos:pos + m] += pop * (0.5 - pan * 0.5)
        fire_r[pos:pos + m] += pop * (0.5 + pan * 0.5)
    rumble = lp(n_l, 95) * 0.05
    return np.stack([wind_l + fire_l + rumble, wind_r + fire_r + rumble], axis=1)


def make_cinematic_score():
    """
    20s original dark-fantasy cinematic orchestral underscore:
      0.0 -  6.5s: Atmospheric D-minor cello drone + delicate harp/piano pulse (mystery)
      6.5 - 11.2s: Tense driving staccato strings & low timpani heartbeat (ambush!)
     11.2 - 15.2s: Heroic soaring brass + full strings swell in D-minor -> Bb -> C -> D5 (Steve saves the day!)
     15.2 - 20.0s: Warm noble resolve with shimmering high strings & piano fade
    """
    t = np.arange(N_SAMPLES) / SR
    score_l = np.zeros(N_SAMPLES, dtype=np.float32)
    score_r = np.zeros(N_SAMPLES, dtype=np.float32)

    def string_pad(freq, t0, t1, amp=0.12, attack=0.6, release=1.2, pan=0.0):
        i0 = max(0, int(t0 * SR))
        i1 = min(N_SAMPLES, int(t1 * SR))
        if i1 <= i0:
            return
        lt = np.arange(i1 - i0) / SR
        dur = lt[-1] + 1e-6
        env = np.minimum(1.0, lt / max(0.05, attack)) * np.minimum(1.0, (dur - lt) / max(0.05, release))
        # Rich detuned string ensemble harmonics
        sig = np.zeros_like(lt, dtype=np.float32)
        for det in (-0.004, 0.0, 0.0045):
            f = freq * (1.0 + det)
            vib = 1.0 + 0.003 * np.sin(2 * math.pi * 4.8 * lt)
            ph = 2 * math.pi * np.cumsum(f * vib) / SR
            sig += (np.sin(ph) * 0.60 + np.sin(2 * ph) * 0.25 + np.sin(3 * ph) * 0.12 + np.sin(4 * ph) * 0.05) / 3.0
        sig = lp(sig, min(3600, freq * 5.5)) * env * amp
        ang = (pan + 1.0) * math.pi * 0.25
        score_l[i0:i1] += sig * math.cos(ang)
        score_r[i0:i1] += sig * math.sin(ang)

    def piano_note(freq, t0, amp=0.14, pan=0.0):
        i0 = int(t0 * SR)
        m = min(int(2.2 * SR), N_SAMPLES - i0)
        if m <= 0 or i0 < 0:
            return
        lt = np.arange(m) / SR
        sig = (
            np.sin(2 * math.pi * freq * lt) * 0.68
            + np.sin(2 * math.pi * 2 * freq * lt) * 0.24 * np.exp(-2.8 * lt)
            + np.sin(2 * math.pi * 3 * freq * lt) * 0.10 * np.exp(-5.0 * lt)
        ) * np.exp(-1.9 * lt) * (1.0 - np.exp(-180 * lt)) * amp
        ang = (pan + 1.0) * math.pi * 0.25
        score_l[i0:i0 + m] += sig * math.cos(ang)
        score_r[i0:i0 + m] += sig * math.sin(ang)

    def war_drum(t0, amp=0.25, freq=62.0):
        i0 = int(t0 * SR)
        m = min(int(0.65 * SR), N_SAMPLES - i0)
        if m <= 0 or i0 < 0:
            return
        lt = np.arange(m) / SR
        sig = np.sin(2 * math.pi * (freq * np.exp(-4.5 * lt) + 35) * lt) * np.exp(-5.2 * lt) * amp
        score_l[i0:i0 + m] += sig * 0.72
        score_r[i0:i0 + m] += sig * 0.72

    # Section 1: Mystery in D minor (0.0 - 7.0s)
    string_pad(73.42, 0.0, 7.6, amp=0.14, attack=1.2, release=1.4, pan=-0.2)   # D2
    string_pad(110.0, 0.4, 7.4, amp=0.10, attack=1.4, release=1.2, pan=0.25)   # A2
    string_pad(293.66, 0.8, 6.8, amp=0.06, attack=1.6, release=1.2, pan=0.15)  # D4
    for nt, f, p in [
        (0.5, 587.33, -0.3), (1.7, 659.25, 0.2), (2.9, 698.46, -0.2),
        (4.1, 659.25, 0.3), (5.3, 587.33, -0.25), (6.1, 523.25, 0.2),
    ]:
        piano_note(f, nt, amp=0.09, pan=p)

    # Section 2: Ambush tension (6.6 - 11.4s)
    string_pad(65.41, 6.6, 11.4, amp=0.17, attack=0.35, release=0.6, pan=-0.1)  # C2
    string_pad(155.56, 7.0, 11.2, amp=0.11, attack=0.5, release=0.5, pan=0.3)   # Eb3 dissonance
    for bt in np.arange(6.8, 11.1, 0.42):
        war_drum(bt, amp=0.18 + 0.04 * (bt - 6.8), freq=66.0)
        piano_note(293.66 if int(bt * 5) % 2 == 0 else 311.13, bt, amp=0.07, pan=-0.25)

    # Section 3: Steve Heroic Entry & Slash (11.2 - 15.6s) — Bb -> C -> Dm heroic brass/strings
    war_drum(11.25, amp=0.36, freq=58.0)
    war_drum(12.25, amp=0.38, freq=54.0)
    string_pad(116.54, 11.1, 13.0, amp=0.22, attack=0.25, release=0.5, pan=-0.2)  # Bb2
    string_pad(233.08, 11.1, 13.0, amp=0.17, attack=0.25, release=0.5, pan=0.25)  # Bb3
    string_pad(349.23, 11.2, 13.0, amp=0.14, attack=0.3, release=0.5, pan=0.0)    # F4
    string_pad(130.81, 12.8, 14.4, amp=0.23, attack=0.25, release=0.6, pan=-0.2)  # C3
    string_pad(261.63, 12.8, 14.4, amp=0.18, attack=0.25, release=0.6, pan=0.25)  # C4
    string_pad(392.00, 12.8, 14.4, amp=0.15, attack=0.25, release=0.6, pan=0.0)   # G4

    # Section 4: Noble Heroic Resolve (14.2 - 20.0s) — D major/open 5th hopeful adventure!
    string_pad(73.42, 14.1, 20.0, amp=0.18, attack=0.5, release=2.0, pan=-0.15)   # D2
    string_pad(146.83, 14.2, 20.0, amp=0.15, attack=0.5, release=2.0, pan=0.2)    # D3
    string_pad(220.00, 14.3, 20.0, amp=0.13, attack=0.6, release=2.0, pan=-0.25)  # A3
    string_pad(369.99, 14.8, 19.9, amp=0.09, attack=0.9, release=2.2, pan=0.25)   # F#4 (Picardy third!)
    string_pad(587.33, 15.2, 19.9, amp=0.07, attack=1.0, release=2.2, pan=0.0)    # D5
    for nt, f, p in [(14.6, 587.33, -0.2), (17.5, 440.0, 0.2), (18.2, 587.33, -0.15), (18.9, 739.99, 0.2)]:
        piano_note(f, nt, amp=0.11, pan=p)

    # Gentle fade out last 1.2s
    fade = np.ones(N_SAMPLES, dtype=np.float32)
    f0 = int(18.6 * SR)
    fade[f0:] = np.linspace(1.0, 0.0, N_SAMPLES - f0) ** 1.5
    return np.stack([score_l * fade, score_r * fade], axis=1)


def extract_lipsync(meta):
    """Build 60fps per-character mouth openness [0..1] synchronized to actual WAV speech."""
    total_frames = int(round(DURATION * FPS))
    lips = {c: [0.0] * total_frames for c in ("jesse", "petra", "steve")}
    for line in meta:
        data, _ = sf.read(line["wav"], dtype="float32")
        ch = line["char"]
        win = int(SR / FPS)
        for f in range(total_frames):
            t_frame = f / FPS
            rel = t_frame - line["start"]
            if 0.0 <= rel < line["duration"]:
                i0 = int(rel * SR)
                seg = data[i0:min(len(data), i0 + win * 2)]
                if len(seg) > 0:
                    rms = float(np.sqrt(np.mean(seg**2)))
                    # Smooth compression to natural mouth opening [0..1]
                    val = min(1.0, (rms / 0.18) ** 0.72)
                    lips[ch][f] = round(val, 3)
    # 3-frame smoothing to avoid mouth jitter
    for ch in lips:
        arr = lips[ch]
        sm = []
        for i in range(len(arr)):
            a = arr[max(0, i - 1)]
            b = arr[i]
            c = arr[min(len(arr) - 1, i + 1)]
            sm.append(round(0.25 * a + 0.5 * b + 0.25 * c, 3))
        lips[ch] = sm
    return lips


def write_subtitles(meta):
    srt_path = os.path.join(AUDIO_DIR, "subtitles.srt")
    ass_path = os.path.join(AUDIO_DIR, "subtitles.ass")

    def fmt_srt(sec):
        ms = int(round(sec * 1000))
        h, ms = divmod(ms, 3600000)
        m, ms = divmod(ms, 60000)
        s, ms = divmod(ms, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    def fmt_ass(sec):
        cs = int(round(sec * 100))
        h, cs = divmod(cs, 360000)
        m, cs = divmod(cs, 6000)
        s, cs = divmod(cs, 100)
        return f"{h}:{m:02d}:{s:02d}.{cs:02d}"

    with open(srt_path, "w", encoding="utf-8") as f:
        for i, line in enumerate(meta, 1):
            f.write(f"{i}\n{fmt_srt(line['start'])} --> {fmt_srt(line['end'] + 0.25)}\n")
            f.write(f"{line['name']}：{line['text']}\n\n")

    # Cinema-grade ASS styling (clean white text, soft shadow, subtle speaker color tag)
    colors = {"jesse": "&H00B5E8FF&", "petra": "&H0094B8FF&", "steve": "&H00FFE699&"}
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cinema,Noto Sans CJK SC,46,&H00F8FAFC&,&H000000FF&,&H0012161F&,&H80000000&,1,0,0,0,100,100,1.5,0,1,2.6,1.8,2,80,80,58,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    with open(ass_path, "w", encoding="utf-8") as f:
        f.write(header)
        for line in meta:
            col = colors.get(line["char"], "&H00FFFFFF&")
            txt = f"{{\\fad(120,180)\\c{col}}}{line['name']}：{{\\c&H00F8FAFC&}}{line['text']}"
            f.write(f"Dialogue: 0,{fmt_ass(line['start'])},{fmt_ass(line['end'] + 0.25)},Cinema,,0,0,0,,{txt}\n")
    print(f"[SUB] Wrote {srt_path} & {ass_path}")


def main():
    meta = asyncio.run(synth_dialogue())
    rng = np.random.default_rng(2026)

    ir_l, ir_r = make_reverb_ir(rt60=1.15, predelay=0.016)
    sfx_bus = np.zeros((N_SAMPLES, 2), dtype=np.float32)
    voice_bus = np.zeros((N_SAMPLES, 2), dtype=np.float32)

    # 1. Ambience bed
    amb = make_ruin_ambience(rng)
    sfx_bus += amb * 0.85

    # 2. Precise footsteps matching walk cycles (0.2s - 4.1s, then 17.8s - 19.6s)
    for ft, pan, heavy in [
        (0.30, -0.22, False), (0.95, -0.18, False), (1.60, -0.16, False), (2.25, -0.14, False), (2.90, -0.12, False), (3.55, -0.10, False),
        (0.55, 0.22, False), (1.20, 0.20, False), (1.85, 0.18, False), (2.50, 0.18, False), (3.15, 0.16, False), (3.80, 0.16, False),
        (17.95, 0.0, True), (18.55, -0.15, False), (18.60, 0.18, False), (19.15, 0.0, True),
    ]:
        add_stereo(sfx_bus, sfx_footstep(rng, heavy=heavy), ft, gain=0.28, pan=pan)

    # 3. Action Foley synced to exact storyboard timestamps
    add_stereo(sfx_bus, sfx_sword_unsheath(rng, enchanted=False), 5.35, gain=0.58, pan=0.22)  # Petra draws sword
    add_stereo(sfx_bus, sfx_bone_rattle(rng), 6.55, gain=0.62, pan=0.35)                      # Skeleton appears above!
    add_stereo(sfx_bus, sfx_bow_draw(rng), 7.80, gain=0.52, pan=0.25)                         # Skeleton draws bow
    add_stereo(sfx_bus, sfx_arrow_whoosh(rng, fast=False), 9.05, gain=0.72, pan=0.15)         # Arrow #1 fired!
    add_stereo(sfx_bus, sfx_steel_parry(rng), 9.58, gain=0.88, pan=0.18)                      # Petra deflects arrow #1!
    add_stereo(sfx_bus, sfx_arrow_whoosh(rng, fast=True), 10.18, gain=0.78, pan=-0.12)        # Arrow #2 fired at Jesse!
    add_stereo(sfx_bus, sfx_heavy_landing(rng), 11.20, gain=0.95, pan=0.0)                    # Steve drops from skylight!
    add_stereo(sfx_bus, sfx_sword_unsheath(rng, enchanted=True), 11.78, gain=0.72, pan=0.05)  # Enchanted diamond sword!
    add_stereo(sfx_bus, sfx_hero_slash_and_shatter(rng), 12.15, gain=0.92, pan=0.0)           # Bullet-time slash + shatter!
    add_stereo(sfx_bus, sfx_footstep(rng, heavy=True), 14.35, gain=0.45, pan=0.0)             # Steve lands & settles

    # Add realistic temple hall convolution reverb to SFX (28% wet)
    sfx_wet_l = signal.fftconvolve(sfx_bus[:, 0], ir_l, mode="full")[:N_SAMPLES]
    sfx_wet_r = signal.fftconvolve(sfx_bus[:, 1], ir_r, mode="full")[:N_SAMPLES]
    sfx_bus[:, 0] = sfx_bus[:, 0] * 0.85 + sfx_wet_l * 0.34
    sfx_bus[:, 1] = sfx_bus[:, 1] * 0.85 + sfx_wet_r * 0.34

    # 4. Character voices with subtle ruin room acoustics (14% wet, crisp presence)
    duck_mask = np.ones(N_SAMPLES, dtype=np.float32)
    for line in meta:
        v, _ = sf.read(line["wav"], dtype="float32")
        # Crisp cinema vocal EQ (gentle low-cut 90Hz + presence boost)
        v = hp(v, 90)
        add_stereo(voice_bus, v, line["start"], gain=line["gain"], pan=line["pan"])
        # Smooth ducking envelope for music during dialogue
        i0 = max(0, int((line["start"] - 0.18) * SR))
        i1 = min(N_SAMPLES, int((line["end"] + 0.25) * SR))
        duck_mask[i0:i1] = 0.28
    # Smooth ducking curve
    b_d, a_d = signal.butter(2, 3.0 / (SR / 2), btype="low")
    duck_mask = signal.filtfilt(b_d, a_d, duck_mask).clip(0.26, 1.0).astype(np.float32)

    v_wet_l = signal.fftconvolve(voice_bus[:, 0], ir_l, mode="full")[:N_SAMPLES]
    v_wet_r = signal.fftconvolve(voice_bus[:, 1], ir_r, mode="full")[:N_SAMPLES]
    voice_bus[:, 0] = voice_bus[:, 0] + v_wet_l * 0.18
    voice_bus[:, 1] = voice_bus[:, 1] + v_wet_r * 0.18

    # 5. Cinematic orchestral score (ducked gracefully under dialogue)
    score_bus = make_cinematic_score()
    score_bus[:, 0] *= duck_mask
    score_bus[:, 1] *= duck_mask

    # 6. Master mix + soft limiter
    mix = voice_bus * 1.15 + sfx_bus * 0.78 + score_bus * 0.72
    # Soft tanh ceiling limiter to avoid any digital clipping
    mix = np.tanh(mix * 1.15) / 1.15
    pk = np.max(np.abs(mix)) + 1e-9
    mix = (mix / pk * 0.90).astype(np.float32)

    raw_wav = os.path.join(AUDIO_DIR, "mix_raw.wav")
    final_wav = os.path.join(AUDIO_DIR, "mix.wav")
    final_m4a = os.path.join(AUDIO_DIR, "mix.m4a")
    sf.write(raw_wav, mix, SR, subtype="PCM_24")

    # EBU R128 loudness normalization to -14.5 LUFS, TP -1.0 dBTP
    subprocess.run(
        [
            FFMPEG, "-y", "-i", raw_wav,
            "-af", "loudnorm=I=-14.5:TP=-1.0:LRA=9",
            "-ar", str(SR), "-ac", "2", final_wav,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            FFMPEG, "-y", "-i", final_wav,
            "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", final_m4a,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    os.remove(raw_wav)

    lips = extract_lipsync(meta)
    with open(os.path.join(AUDIO_DIR, "lipsync.json"), "w", encoding="utf-8") as f:
        json.dump({"fps": FPS, "duration": DURATION, "dialogue": meta, "lips": lips}, f, ensure_ascii=False, indent=2)
    write_subtitles(meta)
    print(f"[MIX] Ready: {final_m4a} ({os.path.getsize(final_m4a) / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
