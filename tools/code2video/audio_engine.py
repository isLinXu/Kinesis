"""Procedural Stereo Soundtrack & Transition SFX Synthesizer for Kinesis Code2Video.

Synthesizes a warm, modern research-keynote electronic ambient score (48 kHz stereo)
with chord progression pads, subtle rhythmic arpeggio plucks, scene-transition air whooshes,
and soft glass-harmonic chimes timed to the exact Planner storyboard cues.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import soundfile as sf
from scipy.signal import butter, filtfilt


SR = 48000


def _midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def _lowpass(sig: np.ndarray, cutoff_hz: float, order: int = 3) -> np.ndarray:
    nyq = 0.5 * SR
    wn = min(0.95, max(0.002, cutoff_hz / nyq))
    b, a = butter(order, wn, btype="low")
    return filtfilt(b, a, sig, axis=0)


def _bandpass(sig: np.ndarray, low_hz: float, high_hz: float, order: int = 2) -> np.ndarray:
    nyq = 0.5 * SR
    lo = min(0.92, max(0.002, low_hz / nyq))
    hi = min(0.98, max(lo + 0.01, high_hz / nyq))
    b, a = butter(order, [lo, hi], btype="band")
    return filtfilt(b, a, sig, axis=0)


def render_soundtrack(timeline: List[Dict[str, object]], out_wav: Path, seed: int = 2026) -> Path:
    rng = np.random.default_rng(seed)
    total_sec = float(timeline[-1]["end_sec"])
    n_samples = int(round(total_sec * SR))
    t = np.arange(n_samples, dtype=np.float64) / SR
    mix = np.zeros((n_samples, 2), dtype=np.float64)

    # ------------------------------------------------------------------
    # 1. Warm Stereo Pad Chord Progression (Am9 -> Fmaj7 -> Cmaj9 -> G6)
    # ------------------------------------------------------------------
    chords = [
        [45, 52, 57, 60, 64, 71],  # Am9
        [41, 48, 53, 57, 60, 64],  # Fmaj7
        [48, 55, 60, 64, 67, 74],  # Cmaj9
        [43, 50, 55, 59, 64, 67],  # G6
    ]
    bar_sec = 4.0
    n_bars = int(np.ceil(total_sec / bar_sec))
    pad = np.zeros((n_samples, 2), dtype=np.float64)

    for b_idx in range(n_bars):
        t0 = b_idx * bar_sec
        t1 = min(total_sec, (b_idx + 1) * bar_sec + 0.35)
        i0 = int(round(t0 * SR))
        i1 = min(n_samples, int(round(t1 * SR)))
        if i1 <= i0:
            continue
        seg_t = np.arange(i1 - i0, dtype=np.float64) / SR
        dur = seg_t[-1] + 1.0 / SR
        # Smooth raised-cosine envelope
        atk = np.clip(seg_t / 0.55, 0.0, 1.0)
        rel = np.clip((dur - seg_t) / 0.65, 0.0, 1.0)
        env = np.sin(0.5 * np.pi * atk) ** 2 * np.sin(0.5 * np.pi * rel) ** 2

        chord = chords[b_idx % len(chords)]
        seg_lr = np.zeros((i1 - i0, 2), dtype=np.float64)
        for v_idx, midi in enumerate(chord):
            f0 = _midi_to_hz(midi)
            # Subtle warm detune across L/R for lush stereo width
            detune = 0.0022 * (1 if v_idx % 2 == 0 else -1)
            fl = f0 * (1.0 - detune)
            fr = f0 * (1.0 + detune)
            w = 0.22 if v_idx == 0 else 0.12
            phase = rng.uniform(0.0, 2.0 * np.pi)
            l_sig = (
                np.sin(2.0 * np.pi * fl * seg_t + phase)
                + 0.32 * np.sin(2.0 * np.pi * 2.0 * fl * seg_t + phase * 0.7)
                + 0.12 * np.sin(2.0 * np.pi * 3.0 * fl * seg_t)
            )
            r_sig = (
                np.sin(2.0 * np.pi * fr * seg_t + phase + 0.4)
                + 0.32 * np.sin(2.0 * np.pi * 2.0 * fr * seg_t + phase * 0.7)
                + 0.12 * np.sin(2.0 * np.pi * 3.0 * fr * seg_t)
            )
            seg_lr[:, 0] += w * l_sig
            seg_lr[:, 1] += w * r_sig
        pad[i0:i1] += seg_lr * env[:, None]

    # Gentle LFO-breathing lowpass warmth on pad
    pad = _lowpass(pad, 1350.0, order=3)
    lfo = 0.86 + 0.14 * np.sin(2.0 * np.pi * 0.18 * t)
    mix += 0.36 * pad * lfo[:, None]

    # ------------------------------------------------------------------
    # 2. Subtle Rhythmic Tech Pluck Arpeggio (112 BPM eighth notes)
    # ------------------------------------------------------------------
    step_sec = 60.0 / 112.0 / 2.0
    arp_patterns = [
        [69, 72, 76, 79, 76, 72, 71, 67],
        [65, 69, 72, 76, 72, 69, 67, 64],
        [67, 72, 74, 79, 76, 74, 72, 67],
        [67, 71, 74, 79, 76, 74, 71, 67],
    ]
    arp = np.zeros((n_samples, 2), dtype=np.float64)
    n_steps = int(total_sec / step_sec)
    for k in range(n_steps):
        onset = k * step_sec
        if onset < 0.8 or onset > total_sec - 2.6:
            continue
        bar_i = int(onset // bar_sec) % len(arp_patterns)
        midi = arp_patterns[bar_i][k % 8]
        # Give musical breathing room: skip occasional beat
        if k % 8 in (3, 7) and (bar_i % 2 == 1):
            continue
        f0 = _midi_to_hz(midi)
        dur = 0.42
        i0 = int(round(onset * SR))
        i1 = min(n_samples, i0 + int(round(dur * SR)))
        if i1 <= i0:
            continue
        st = np.arange(i1 - i0, dtype=np.float64) / SR
        env = (1.0 - np.exp(-st / 0.008)) * np.exp(-st / 0.115)
        tone = np.sin(2.0 * np.pi * f0 * st) + 0.25 * np.sin(2.0 * np.pi * 2.0 * f0 * st) * np.exp(-st / 0.045)
        pan = 0.5 + 0.28 * np.sin(k * 0.9)
        vel = 0.85 if (k % 4 == 0) else 0.58
        arp[i0:i1, 0] += vel * tone * env * np.sqrt(1.0 - pan)
        arp[i0:i1, 1] += vel * tone * env * np.sqrt(pan)

    arp = _lowpass(arp, 3400.0, order=2)
    mix += 0.15 * arp

    # ------------------------------------------------------------------
    # 3. Clean Sub-Pulse Kick/Heart at 112 BPM quarter notes (ultra soft)
    # ------------------------------------------------------------------
    beat_sec = 60.0 / 112.0
    n_beats = int(total_sec / beat_sec)
    for b in range(n_beats):
        onset = b * beat_sec
        if onset < 1.2 or onset > total_sec - 2.8:
            continue
        if b % 2 != 0:
            continue
        i0 = int(round(onset * SR))
        dur = 0.18
        i1 = min(n_samples, i0 + int(round(dur * SR)))
        st = np.arange(i1 - i0, dtype=np.float64) / SR
        freq = 54.0 + 48.0 * np.exp(-st / 0.025)
        phase = 2.0 * np.pi * np.cumsum(freq) / SR
        env = (1.0 - np.exp(-st / 0.004)) * np.exp(-st / 0.065)
        pulse = 0.11 * np.sin(phase) * env
        mix[i0:i1, 0] += pulse
        mix[i0:i1, 1] += pulse

    # ------------------------------------------------------------------
    # 4. Scene-Transition Soft Air Whooshes & Metric Glass Chimes
    # ------------------------------------------------------------------
    noise_full = rng.normal(0.0, 1.0, size=(n_samples, 2))
    noise_air = _bandpass(noise_full, 420.0, 2600.0, order=2)

    chime_scale = [76, 79, 81, 83, 86, 88]
    chime_cursor = 0
    for s_idx, sc in enumerate(timeline):
        s_start = float(sc["start_sec"])
        # Soft air whoosh on transitions (scenes 2..8)
        if s_idx > 0:
            w_t0 = max(0.0, s_start - 0.28)
            w_t1 = min(total_sec, s_start + 0.36)
            i0, i1 = int(round(w_t0 * SR)), int(round(w_t1 * SR))
            if i1 > i0:
                u = np.linspace(0.0, 1.0, i1 - i0)
                env = np.sin(np.pi * u) ** 2.2
                mix[i0:i1] += 0.085 * noise_air[i0:i1] * env[:, None]

        # Sparkling metric reveal chimes
        for off in sc.get("chime_offsets", []):
            ct = s_start + float(off)
            if ct >= total_sec - 0.4:
                continue
            i0 = int(round(ct * SR))
            dur = 0.72
            i1 = min(n_samples, i0 + int(round(dur * SR)))
            if i1 <= i0:
                continue
            st = np.arange(i1 - i0, dtype=np.float64) / SR
            midi = chime_scale[chime_cursor % len(chime_scale)]
            chime_cursor += 1
            f0 = _midi_to_hz(midi)
            env = (1.0 - np.exp(-st / 0.006)) * np.exp(-st / 0.22)
            bell = (
                0.70 * np.sin(2.0 * np.pi * f0 * st)
                + 0.22 * np.sin(2.0 * np.pi * 2.0 * f0 * st) * np.exp(-st / 0.12)
                + 0.08 * np.sin(2.0 * np.pi * 3.0 * f0 * st) * np.exp(-st / 0.08)
            )
            pan = 0.38 if (chime_cursor % 2 == 0) else 0.62
            mix[i0:i1, 0] += 0.095 * bell * env * np.sqrt(1.0 - pan)
            mix[i0:i1, 1] += 0.095 * bell * env * np.sqrt(pan)

    # ------------------------------------------------------------------
    # 5. Master Fade-In/Out & Soft-Knee Limiting
    # ------------------------------------------------------------------
    fi = int(round(0.9 * SR))
    fo = int(round(2.4 * SR))
    if fi > 0:
        mix[:fi] *= np.linspace(0.0, 1.0, fi)[:, None] ** 1.5
    if fo > 0:
        mix[-fo:] *= np.linspace(1.0, 0.0, fo)[:, None] ** 1.8

    peak = float(np.max(np.abs(mix))) + 1e-9
    mix = mix * (0.82 / peak)
    mix = np.tanh(mix * 1.15) / np.tanh(1.15) * 0.84

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), mix.astype(np.float32), SR, subtype="PCM_16")
    return out_wav
