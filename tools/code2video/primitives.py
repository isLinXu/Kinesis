"""Programmatic Motion-Graphics Primitives for Kinesis Code2Video.

Provides smooth easing curves, font management, cached high-DPI image viewports
with Ken Burns motion, glassmorphic cards, animated bar charts, and progress chrome.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .storyboard import VIDEO_HEIGHT, VIDEO_WIDTH


ROOT = Path(__file__).resolve().parent.parent.parent
ASSETS_DIR = ROOT / "docs" / "assets"
MUJOCO_FRAMES_DIR = ROOT / "benchmarks" / "results" / "mujoco_frames"

AVENIR = "/System/Library/Fonts/Avenir Next.ttc"
MENLO = "/System/Library/Fonts/Menlo.ttc"
HIRAGINO = "/System/Library/Fonts/Hiragino Sans GB.ttc"


# ==============================================================================
# Easing & Color Helpers
# ==============================================================================

def clamp01(x: float) -> float:
    return 0.0 if x <= 0.0 else (1.0 if x >= 1.0 else x)


def smoothstep(t: float, t0: float, t1: float) -> float:
    if t1 <= t0:
        return 1.0 if t >= t1 else 0.0
    x = clamp01((t - t0) / (t1 - t0))
    return x * x * (3.0 - 2.0 * x)


def ease_out_cubic(t: float, t0: float, t1: float) -> float:
    x = clamp01((t - t0) / max(1e-6, t1 - t0))
    return 1.0 - (1.0 - x) ** 3


def ease_out_quint(t: float, t0: float, t1: float) -> float:
    x = clamp01((t - t0) / max(1e-6, t1 - t0))
    return 1.0 - (1.0 - x) ** 5


def ease_in_out_cubic(t: float, t0: float, t1: float) -> float:
    x = clamp01((t - t0) / max(1e-6, t1 - t0))
    return 4.0 * x * x * x if x < 0.5 else 1.0 - ((-2.0 * x + 2.0) ** 3) / 2.0


def hex_rgb(h: str) -> Tuple[int, int, int]:
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def mix_rgb(a: Tuple[int, int, int], b: Tuple[int, int, int], alpha: float) -> Tuple[int, int, int]:
    k = clamp01(alpha)
    return (
        int(round(a[0] * (1.0 - k) + b[0] * k)),
        int(round(a[1] * (1.0 - k) + b[1] * k)),
        int(round(a[2] * (1.0 - k) + b[2] * k)),
    )


# ==============================================================================
# Cached Font & Image Asset Loaders
# ==============================================================================

@lru_cache(maxsize=128)
def get_font(family: str, size: int) -> ImageFont.FreeTypeFont:
    """Return crisp macOS system font (`heavy`, `bold`, `demi`, `medium`, `reg`, `mono`, `mono_bold`, `cjk`)."""
    spec = {
        "heavy": (AVENIR, 8),
        "bold": (AVENIR, 0),
        "demi": (AVENIR, 2),
        "medium": (AVENIR, 5),
        "reg": (AVENIR, 7),
        "mono": (MENLO, 0),
        "mono_bold": (MENLO, 1),
        "cjk": (HIRAGINO, 2),
    }
    path, idx = spec.get(family, (AVENIR, 7))
    try:
        return ImageFont.truetype(path, size, index=idx)
    except Exception:
        return ImageFont.load_default()


@lru_cache(maxsize=32)
def load_asset(name: str) -> Image.Image:
    for base in (ASSETS_DIR, MUJOCO_FRAMES_DIR):
        p = base / name
        if p.is_file():
            return Image.open(p).convert("RGB")
    raise FileNotFoundError(f"Asset not found: {name}")


@lru_cache(maxsize=32)
def _cached_backdrop(accent_hex: str) -> np.ndarray:
    """Pre-compute rich obsidian-navy gradient backdrop with dual ambient light orbs + subtle grid."""
    h, w = VIDEO_HEIGHT, VIDEO_WIDTH
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]

    # Deep slate gradient (#060913 -> #0B1222)
    r = 6.0 + 6.0 * y
    g = 9.0 + 10.0 * y
    b = 19.0 + 17.0 * y

    ar, ag, ab = hex_rgb(accent_hex)
    # Soft top-right ambient radial orb
    d1 = ((x - 0.84) * 1.45) ** 2 + ((y - 0.14) * 1.15) ** 2
    g1 = np.exp(-d1 * 4.2) * 0.22
    # Soft bottom-left counter-glow in indigo/cyan
    d2 = ((x - 0.14) * 1.35) ** 2 + ((y - 0.88) * 1.2) ** 2
    g2 = np.exp(-d2 * 4.8) * 0.15

    r = np.clip(r + ar * g1 + 56.0 * g2, 0, 255)
    g = np.clip(g + ag * g1 + 98.0 * g2, 0, 255)
    b = np.clip(b + ab * g1 + 215.0 * g2, 0, 255)

    img = np.stack([r, g, b], axis=-1).astype(np.uint8)

    # Subtle optical-table coordinate grid (60 px spacing)
    grid_mask = np.zeros((h, w), dtype=np.float32)
    grid_mask[::60, :] = 1.0
    grid_mask[:, ::60] = 1.0
    # Fade grid gently toward edges
    vignette = np.exp(-(((x - 0.5) * 1.35) ** 2 + ((y - 0.5) * 1.35) ** 2))
    alpha_grid = 0.045 * grid_mask * vignette
    img = np.clip(img.astype(np.float32) * (1.0 - alpha_grid[:, :, None]) + np.array([148, 163, 184], dtype=np.float32) * alpha_grid[:, :, None], 0, 255).astype(np.uint8)
    return img


def make_canvas(accent_hex: str, t_global: float) -> Image.Image:
    """Create a 1920x1080 RGBA canvas with subtly animated ambient optical bokeh."""
    base = _cached_backdrop(accent_hex).copy()
    im = Image.fromarray(base, mode="RGB").convert("RGBA")
    od = ImageDraw.Draw(im, "RGBA")
    ar, ag, ab = hex_rgb(accent_hex)

    # Gentle drifting technical telemetry dots (low opacity, zero distraction)
    for i in range(10):
        px = int(((i * 211 + t_global * (11 + (i % 4) * 4)) % (VIDEO_WIDTH + 120)) - 60)
        py = int(110 + ((i * 137) % 860) + 18.0 * math.sin(t_global * 0.7 + i * 1.3))
        rad = 2 + (i % 3)
        od.ellipse((px - rad, py - rad, px + rad, py + rad), fill=(ar, ag, ab, 48))
    return im


# ==============================================================================
# Drawing Helpers (Cards, Pills, Headers, Viewports, Charts)
# ==============================================================================

@lru_cache(maxsize=128)
def _rounded_mask(vw: int, vh: int, radius: int) -> Image.Image:
    mask_2x = Image.new("L", (vw * 2, vh * 2), 0)
    md = ImageDraw.Draw(mask_2x)
    md.rounded_rectangle((0, 0, vw * 2 - 1, vh * 2 - 1), radius=radius * 2, fill=255)
    return mask_2x.resize((vw, vh), Image.Resampling.LANCZOS)


def draw_glass_card(
    canvas: Image.Image,
    box: Tuple[int, int, int, int],
    radius: int = 20,
    fill: Tuple[int, int, int, int] = (15, 23, 42, 212),
    border: Tuple[int, int, int, int] = (51, 65, 85, 195),
    border_w: int = 2,
    top_glow_rgb: Optional[Tuple[int, int, int]] = None,
) -> None:
    x0, y0, x1, y1 = box
    d = ImageDraw.Draw(canvas, "RGBA")
    d.rounded_rectangle((x0, y0, x1, y1), radius=radius, fill=fill, outline=border, width=border_w)
    if top_glow_rgb is not None:
        tr, tg, tb = top_glow_rgb
        d.rounded_rectangle((x0 + 24, y0, x1 - 24, y0 + 3), radius=2, fill=(tr, tg, tb, 210))


def draw_pill(
    canvas: Image.Image,
    x: int,
    y: int,
    text: str,
    accent: Tuple[int, int, int],
    font_size: int = 18,
    fill_alpha: int = 44,
    text_color: Optional[Tuple[int, int, int, int]] = None,
    pad_x: int = 16,
    pad_y: int = 7,
) -> int:
    """Draw a rounded badge pill and return its width."""
    font = get_font("mono_bold", font_size)
    d = ImageDraw.Draw(canvas, "RGBA")
    tb = d.textbbox((0, 0), text, font=font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    w = tw + pad_x * 2
    h = th + pad_y * 2
    r, g, b = accent
    d.rounded_rectangle((x, y, x + w, y + h), radius=h // 2, fill=(r, g, b, fill_alpha), outline=(r, g, b, 185), width=2)
    tc = text_color or (min(255, r + 90), min(255, g + 90), min(255, b + 90), 255)
    d.text((x + pad_x - tb[0], y + pad_y - tb[1]), text, font=font, fill=tc)
    return w


def draw_scene_header(
    canvas: Image.Image,
    chapter: str,
    title: str,
    subtitle: str,
    accent_hex: str,
    t_local: float,
) -> int:
    """Draw standardized top chapter header and return bottom Y coordinate."""
    accent = hex_rgb(accent_hex)
    k = ease_out_cubic(t_local, 0.0, 0.55)
    dy = int(round((1.0 - k) * 22.0))
    alpha = int(round(255 * clamp01(k * 1.25)))

    d = ImageDraw.Draw(canvas, "RGBA")
    draw_pill(canvas, 72, 46 + dy, chapter, accent, font_size=16, fill_alpha=int(48 * k))

    bf = get_font("mono_bold", 16)
    brand_txt = "KINESIS · RUA v2"
    bb = d.textbbox((0, 0), brand_txt, font=bf)
    d.text((VIDEO_WIDTH - 72 - (bb[2] - bb[0]), 54), brand_txt, font=bf, fill=(148, 163, 184, int(190 * k)))

    tf = get_font("bold", 44)
    d.text((72, 92 + dy), title, font=tf, fill=(248, 250, 252, alpha))

    sf = get_font("medium", 21)
    d.text((72, 150 + dy), subtitle, font=sf, fill=(148, 163, 184, int(235 * k)))

    rule_w = int(round(1776 * ease_out_cubic(t_local, 0.1, 0.75)))
    d.rectangle((72, 188, 72 + rule_w, 190), fill=(accent[0], accent[1], accent[2], 125))
    return 206


def paste_image_viewport(
    canvas: Image.Image,
    asset_name: str,
    box: Tuple[int, int, int, int],
    zoom: float = 1.0,
    pan_xy: Tuple[float, float] = (0.0, 0.0),
    fit: str = "cover",
    radius: int = 18,
    border_rgba: Tuple[int, int, int, int] = (71, 85, 105, 200),
    caption: Optional[str] = None,
    badge: Optional[Tuple[str, Tuple[int, int, int]]] = None,
    bg_fill: Tuple[int, int, int] = (10, 15, 28),
    alpha: float = 1.0,
) -> None:
    """Paste a real image asset into a crisp rounded viewport with Ken Burns zoom/pan."""
    x0, y0, x1, y1 = box
    vw, vh = max(1, x1 - x0), max(1, y1 - y0)
    src = load_asset(asset_name)
    sw, sh = src.size

    if fit == "contain":
        scale = min(vw / sw, vh / sh) * max(1.0, zoom)
        nw, nh = max(1, int(round(sw * scale))), max(1, int(round(sh * scale)))
        resized = src.resize((nw, nh), Image.Resampling.BILINEAR)
        frame = Image.new("RGB", (vw, vh), bg_fill)
        ox = (vw - nw) // 2 + int(round(pan_xy[0] * vw))
        oy = (vh - nh) // 2 + int(round(pan_xy[1] * vh))
        frame.paste(resized, (ox, oy))
    else:
        target_ar = vw / vh
        src_ar = sw / sh
        if src_ar > target_ar:
            crop_h = sh / max(1.0, zoom)
            crop_w = crop_h * target_ar
        else:
            crop_w = sw / max(1.0, zoom)
            crop_h = crop_w / target_ar
        cx = sw * 0.5 + pan_xy[0] * max(0.0, (sw - crop_w) * 0.5)
        cy = sh * 0.5 + pan_xy[1] * max(0.0, (sh - crop_h) * 0.5)
        cx = min(max(cx, crop_w * 0.5), sw - crop_w * 0.5)
        cy = min(max(cy, crop_h * 0.5), sh - crop_h * 0.5)
        crop_box = (cx - crop_w * 0.5, cy - crop_h * 0.5, cx + crop_w * 0.5, cy + crop_h * 0.5)
        frame = src.crop(crop_box).resize((vw, vh), Image.Resampling.BILINEAR)

    rgba = frame.convert("RGBA")

    if caption:
        sd = ImageDraw.Draw(rgba, "RGBA")
        bar_h = 46
        for dy in range(0, bar_h, 2):
            a = int(round(205 * (dy / max(1, bar_h - 1)) ** 1.3))
            sd.rectangle((0, vh - bar_h + dy, vw, vh - bar_h + dy + 2), fill=(5, 9, 19, a))
        cf = get_font("demi", 18)
        sd.text((18, vh - 33), caption, font=cf, fill=(241, 245, 249, 245))

    if badge:
        b_txt, b_rgb = badge
        draw_pill(rgba, 14, 14, b_txt, b_rgb, font_size=14, fill_alpha=185, text_color=(255, 255, 255, 255), pad_x=12, pad_y=5)

    base_mask = _rounded_mask(vw, vh, radius)
    a_clamped = clamp01(alpha)
    if a_clamped < 0.995:
        mask = base_mask.point(lambda p: int(p * a_clamped))
    else:
        mask = base_mask

    rgba.putalpha(mask)
    canvas.alpha_composite(rgba, dest=(x0, y0))
    ld = ImageDraw.Draw(canvas, "RGBA")
    ba = int(round(border_rgba[3] * a_clamped))
    ld.rounded_rectangle((x0, y0, x1, y1), radius=radius, outline=(border_rgba[0], border_rgba[1], border_rgba[2], ba), width=2)


def draw_progress_chrome(
    canvas: Image.Image,
    t_global: float,
    total_sec: float,
    timeline: List[Dict[str, object]],
    active_idx: int,
) -> None:
    """Render sleek bottom 8-chapter progress indicator strip."""
    d = ImageDraw.Draw(canvas, "RGBA")

    bar_y = VIDEO_HEIGHT - 22
    left = 72
    total_w = VIDEO_WIDTH - 144
    gap = 8
    n = len(timeline)
    seg_w = (total_w - gap * (n - 1)) / n

    for i, sc in enumerate(timeline):
        sx0 = int(round(left + i * (seg_w + gap)))
        sx1 = int(round(sx0 + seg_w))
        accent = hex_rgb(str(sc["accent_hex"]))
        d.rounded_rectangle((sx0, bar_y, sx1, bar_y + 5), radius=3, fill=(30, 41, 59, 210))
        if i < active_idx:
            d.rounded_rectangle((sx0, bar_y, sx1, bar_y + 5), radius=3, fill=(accent[0], accent[1], accent[2], 210))
        elif i == active_idx:
            s0 = float(sc["start_sec"])
            dur = max(0.1, float(sc["duration"]))
            frac = clamp01((t_global - s0) / dur)
            fx1 = max(sx0 + 6, int(round(sx0 + (sx1 - sx0) * frac)))
            d.rounded_rectangle((sx0, bar_y, fx1, bar_y + 5), radius=3, fill=(accent[0], accent[1], accent[2], 255))
