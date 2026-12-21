"""Broadcast Voiceover Narration + Sidechain-Ducked Stereo Score Mixer for Kinesis Code2Video v2.

Synthesizes synchronized spoken narration clips via macOS `say` (Daniel en_GB, gracefully
falling back to pure score if unavailable), applies voice clarity EQ & normalization, and
smoothly sidechain-ducks our procedural stereo ambient score under every spoken phrase.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import imageio_ffmpeg
import numpy as np
import soundfile as sf
from scipy.signal import butter, filtfilt, fftconvolve

from .audio_engine import SR, render_soundtrack


def _highpass(sig: np.ndarray, cutoff_hz: float = 85.0) -> np.ndarray:
    wn = min(0.9, max(0.001, cutoff_hz / (0.5 * SR)))
    b, a = butter(2, wn, btype="high")
    return filtfilt(b, a, sig)


def _synth_voice_line(text: str, voice: str = "Daniel", rate: int = 186) -> np.ndarray:
    """Synthesize a clean 48 kHz mono float64 narration clip via macOS `say` + FFmpeg."""
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory() as td:
        aiff = Path(td) / "line.aiff"
        wav = Path(td) / "line.wav"
        try:
            subprocess.run(
                ["/usr/bin/say", "-v", voice, "-r", str(rate), "-o", str(aiff), text],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=60,
            )
            if not aiff.is_file() or aiff.stat().st_size < 5000:
                return np.zeros(0, dtype=np.float64)
            subprocess.run(
                [ffmpeg, "-y", "-i", str(aiff), "-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le", str(wav)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=60,
            )
            data, _ = sf.read(str(wav), dtype="float64")
            if data.ndim > 1:
                data = data.mean(axis=1)
            if len(data) < 400:
                return np.zeros(0, dtype=np.float64)
            # Trim leading/trailing digital silence cleanly
            nz = np.where(np.abs(data) > 0.004)[0]
            if len(nz) > 100:
                i0 = max(0, int(nz[0]) - int(0.03 * SR))
                i1 = min(len(data), int(nz[-1]) + int(0.06 * SR))
                data = data[i0:i1]
            data = _highpass(data, 85.0)
            rms = float(np.sqrt(np.mean(data ** 2)) + 1e-9)
            data = data * (0.145 / rms)
            return np.clip(data, -0.88, 0.88)
        except Exception:
            return np.zeros(0, dtype=np.float64)


def mix_narrated_soundtrack(
    segments: List[Dict[str, object]],
    narration_cues: List[Tuple[float, str]],
    out_wav: Path,
    voice: str = "Daniel",
    rate: int = 186,
    seed: int = 2026,
) -> Dict[str, object]:
    """Generate procedural music bed + sidechain-ducked voiceover stereo mix."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    bed_wav = out_wav.with_name(out_wav.stem + "_bed.wav")
    render_soundtrack(segments, bed_wav, seed=seed)
    music, _ = sf.read(str(bed_wav), dtype="float64")
    if music.ndim == 1:
        music = np.stack([music, music], axis=-1)
    n_samples = music.shape[0]

    voice_track = np.zeros(n_samples, dtype=np.float64)
    activity = np.zeros(n_samples, dtype=np.float64)
    lines_ok = 0

    for t_start, line in narration_cues:
        clip = _synth_voice_line(line, voice=voice, rate=rate)
        if len(clip) == 0:
            continue
        lines_ok += 1
        i0 = max(0, int(round(t_start * SR)))
        i1 = min(n_samples, i0 + len(clip))
        if i1 <= i0:
            continue
        seg = clip[: i1 - i0]
        voice_track[i0:i1] += seg
        # Mark speech activity window (with 180ms pre/post ducking margin)
        d0 = max(0, i0 - int(0.18 * SR))
        d1 = min(n_samples, i1 + int(0.24 * SR))
        activity[d0:d1] = 1.0

    # Smooth sidechain gain envelope (ducks music to 0.34x while speaking, 0.80x between cues)
    if lines_ok > 0:
        win = int(0.22 * SR)
        kernel = np.hanning(max(3, win))
        kernel /= kernel.sum()
        smooth_act = fftconvolve(activity, kernel, mode="same")
        duck_gain = 0.78 - 0.44 * np.clip(smooth_act, 0.0, 1.0)
    else:
        duck_gain = np.full(n_samples, 0.85, dtype=np.float64)

    mix = music * duck_gain[:, None]
    mix[:, 0] += voice_track * 0.92
    mix[:, 1] += voice_track * 0.92

    # Gentle broadcast limiter
    peak = float(np.max(np.abs(mix))) + 1e-9
    if peak > 0.92:
        mix = mix * (0.90 / peak)
    mix = np.tanh(mix * 1.06) / np.tanh(1.06) * 0.90

    sf.write(str(out_wav), mix.astype(np.float32), SR, subtype="PCM_16")
    try:
        bed_wav.unlink(missing_ok=True)
    except Exception:
        pass
    return {"wav": str(out_wav), "duration_sec": round(n_samples / SR, 2), "voice_lines": lines_ok}
