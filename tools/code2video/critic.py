"""Stage 3 (Visual Critic): Keyframe Extraction, Contact Sheet, and Visual QA Diagnostics.

Renders peak keyframes for every scene in the Planner storyboard, runs quantitative
layout/contrast/sharpness checks, and assembles an annotated contact sheet for
multimodal VLM / human visual inspection and iterative refinement.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .primitives import draw_progress_chrome, get_font, hex_rgb
from .scenes import SCENE_RENDERERS
from .storyboard import STORYBOARD, VIDEO_HEIGHT, VIDEO_WIDTH, compute_timeline, total_duration_sec


def render_frame_at(t_global: float, timeline: List[Dict[str, Any]], total_sec: float) -> Image.Image:
    """Render composite frame at global timestamp `t_global` with smooth scene cross-dissolves."""
    active: List[tuple[int, Dict[str, Any]]] = []
    for idx, sc in enumerate(timeline):
        if float(sc["start_sec"]) <= t_global <= float(sc["end_sec"]) + 1e-6:
            active.append((idx, sc))
    if not active:
        active = [(len(timeline) - 1, timeline[-1])]

    if len(active) == 1:
        idx, sc = active[0]
        spec = STORYBOARD[idx]
        t_local = max(0.0, t_global - float(sc["start_sec"]))
        img = SCENE_RENDERERS[spec.scene_id](t_local, t_global, spec)
        draw_progress_chrome(img, t_global, total_sec, timeline, idx)
        return img.convert("RGB")

    # Cross-dissolve overlap between outgoing scene (prev) and incoming scene (curr)
    (idx_a, sc_a), (idx_b, sc_b) = active[0], active[1]
    spec_a, spec_b = STORYBOARD[idx_a], STORYBOARD[idx_b]
    ta = max(0.0, t_global - float(sc_a["start_sec"]))
    tb = max(0.0, t_global - float(sc_b["start_sec"]))
    ov_dur = max(1e-4, float(sc_a["end_sec"]) - float(sc_b["start_sec"]))
    u = max(0.0, min(1.0, (t_global - float(sc_b["start_sec"])) / ov_dur))
    alpha = u * u * (3.0 - 2.0 * u)

    img_a = SCENE_RENDERERS[spec_a.scene_id](ta, t_global, spec_a)
    img_b = SCENE_RENDERERS[spec_b.scene_id](tb, t_global, spec_b)
    blended = Image.blend(img_a, img_b, alpha)
    draw_progress_chrome(blended, t_global, total_sec, timeline, idx_b if alpha >= 0.5 else idx_a)
    return blended.convert("RGB")


def evaluate_visual_quality(rgb: np.ndarray) -> Dict[str, Any]:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mean_luma = float(gray.mean())
    std_luma = float(gray.std())
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # Check outer 36px safe margin isn't overly cluttered (high-luminance text bleed)
    border_mask = np.zeros_like(gray, dtype=bool)
    border_mask[:34, :] = True
    border_mask[-14:, :] = True
    border_mask[:, :36] = True
    border_mask[:, -36:] = True
    border_bright_pct = float((gray[border_mask] > 180).mean() * 100.0)

    issues: List[str] = []
    if mean_luma < 12.0:
        issues.append("too_dark")
    if std_luma < 22.0:
        issues.append("low_contrast")
    if sharpness < 18.0:
        issues.append("blurry")
    if border_bright_pct > 2.5:
        issues.append("safe_margin_overflow")

    return {
        "mean_luma": round(mean_luma, 1),
        "contrast_std": round(std_luma, 1),
        "laplacian_sharpness": round(sharpness, 1),
        "border_bright_pct": round(border_bright_pct, 2),
        "status": "PASS" if not issues else "WARN",
        "issues": issues,
    }


def run_visual_critic(out_dir: Path) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    kf_dir = out_dir / "keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)

    timeline = compute_timeline(STORYBOARD)
    tot = total_duration_sec(STORYBOARD)
    records: List[Dict[str, Any]] = []
    thumbs: List[Image.Image] = []

    for idx, sc in enumerate(timeline):
        spec = STORYBOARD[idx]
        t_kf = float(sc["start_sec"]) + float(sc["duration"]) * spec.keyframe_frac
        frame = render_frame_at(t_kf, timeline, tot)
        kf_path = kf_dir / f"{spec.scene_id}.png"
        frame.save(kf_path, optimize=True)

        metrics = evaluate_visual_quality(np.asarray(frame))
        rec = {
            "scene_id": spec.scene_id,
            "chapter": spec.chapter,
            "t_keyframe_sec": round(t_kf, 2),
            "path": str(kf_path),
            **metrics,
        }
        records.append(rec)
        print(
            f"  [Critic {idx + 1}/8] {spec.scene_id:20s} t={t_kf:5.2f}s | "
            f"luma={metrics['mean_luma']:5.1f} std={metrics['contrast_std']:5.1f} "
            f"sharp={metrics['laplacian_sharpness']:6.1f} border={metrics['border_bright_pct']:4.2f}% -> {metrics['status']}",
            flush=True,
        )

        # Create crisp 960x540 thumbnail for 2x4 contact sheet
        th = frame.resize((960, 540), Image.Resampling.LANCZOS)
        td = ImageDraw.Draw(th)
        col = hex_rgb(spec.accent_hex)
        td.rectangle((0, 0, 960, 32), fill=(8, 13, 24))
        td.text((12, 6), f"{spec.chapter}  ({spec.scene_id} @ {t_kf:.1f}s)  [{metrics['status']}]", font=get_font("mono_bold", 15), fill=col)
        thumbs.append(th)

    # Assemble 2x4 Contact Sheet (1920x2160)
    sheet = Image.new("RGB", (1920, 2160), (6, 9, 19))
    for i, th in enumerate(thumbs):
        r, c = divmod(i, 2)
        sheet.paste(th, (c * 960, r * 540))
    sheet_path = out_dir / "critic_contact_sheet.png"
    sheet.save(sheet_path, optimize=True)

    report = {
        "total_scenes": len(records),
        "passed": sum(1 for r in records if r["status"] == "PASS"),
        "contact_sheet": str(sheet_path),
        "scenes": records,
    }
    (out_dir / "critic_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
