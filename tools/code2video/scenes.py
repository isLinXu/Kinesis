"""Stage 2 (Coder): Programmatic 8-Scene Renderers for Kinesis Code2Video.

Each scene function maps `(t_local, t_global, spec)` -> crisp 1920x1080 RGBA frame,
combining vector motion graphics, live animated charts, waveforms, architectural
spotlights, and real 3D PBR / MuJoCo visual captures.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw

from .primitives import (
    clamp01,
    draw_glass_card,
    draw_pill,
    draw_scene_header,
    ease_in_out_cubic,
    ease_out_cubic,
    ease_out_quint,
    get_font,
    hex_rgb,
    make_canvas,
    mix_rgb,
    paste_image_viewport,
    smoothstep,
)
from .storyboard import SceneSpec, VIDEO_HEIGHT, VIDEO_WIDTH


# ==============================================================================
# Scene 1: Hero Title & Studio Reveal
# ==============================================================================

def render_s01_hero(t: float, tg: float, spec: SceneSpec) -> Image.Image:
    canvas = make_canvas(spec.accent_hex, tg)
    ov = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    cyan = hex_rgb("#38BDF8")
    violet = hex_rgb("#818CF8")
    emerald = hex_rgb("#34D399")
    amber = hex_rgb("#F59E0B")

    # Subtle animated orbital trajectory rings in background top half
    ring_k = ease_out_cubic(t, 0.0, 1.4)
    cx, cy = VIDEO_WIDTH // 2, 235
    for r_idx, (rx, ry, col, spd) in enumerate([
        (560, 130, cyan, 0.45),
        (440, 102, violet, -0.35),
    ]):
        pts = []
        steps = 90
        max_s = int(steps * ring_k)
        for i in range(max_s + 1):
            ang = (i / steps) * 2.0 * math.pi + tg * spd
            px = cx + rx * math.cos(ang)
            py = cy + ry * math.sin(ang)
            pts.append((px, py))
        if len(pts) > 2:
            d.line(pts, fill=(col[0], col[1], col[2], 42), width=2)
            # Moving node along spline
            hx, hy = pts[-1]
            d.ellipse((hx - 5, hy - 5, hx + 5, hy + 5), fill=(col[0], col[1], col[2], 180))

    # Top open-source pill
    k_top = ease_out_cubic(t, 0.1, 0.7)
    pill_text = "OPEN-SOURCE EMBODIED AI FRAMEWORK  ·  APACHE 2.0"
    pf = get_font("mono_bold", 16)
    pb = d.textbbox((0, 0), pill_text, font=pf)
    pw = pb[2] - pb[0] + 36
    draw_pill(ov, (VIDEO_WIDTH - pw) // 2, int(68 + (1 - k_top) * 18), pill_text, cyan, font_size=16, fill_alpha=int(44 * k_top))

    # Massive Hero Title "KINESIS"
    k_title = ease_out_quint(t, 0.2, 1.1)
    tf = get_font("heavy", 112)
    title_txt = "KINESIS"
    tb = d.textbbox((0, 0), title_txt, font=tf)
    tw = tb[2] - tb[0]
    tx = (VIDEO_WIDTH - tw) // 2
    ty = int(118 + (1.0 - k_title) * 32)
    d.text((tx, ty), title_txt, font=tf, fill=(248, 250, 252, int(255 * k_title)))

    # Gradient accent rule under title
    rw = int(round(460 * ease_out_cubic(t, 0.5, 1.25)))
    rx0 = (VIDEO_WIDTH - rw) // 2
    for x in range(rx0, rx0 + max(1, rw), 4):
        frac = (x - rx0) / max(1, rw)
        c = mix_rgb(cyan, violet, frac)
        d.rectangle((x, 246, min(rx0 + rw, x + 4), 251), fill=(c[0], c[1], c[2], 230))

    # Subtitle
    k_sub = ease_out_cubic(t, 0.65, 1.4)
    sf = get_font("demi", 30)
    sub_txt = "Real-Time Full-Duplex World-Model Robot-Using Agent (RUA)"
    sb = d.textbbox((0, 0), sub_txt, font=sf)
    sx = (VIDEO_WIDTH - (sb[2] - sb[0])) // 2
    d.text((sx, int(268 + (1 - k_sub) * 18)), sub_txt, font=sf, fill=(203, 213, 225, int(245 * k_sub)))

    canvas.alpha_composite(ov)

    # 4 Hero KPI Cards
    kpis = [
        ("99 / 99", "Official MuJoCo Tasks", "96.8% across 247 eps", emerald, 1.0),
        ("246.3 Hz", "Kinesis-JEPA v2 MPS", "0.9976 Surprise AUC", violet, 1.3),
        ("0.0%", "Chaos Safety Violations", "0/100 Collisions & Overlaps", cyan, 1.6),
        ("4 Ch × 6 Worlds", "Multi-Embodiment Bus", "Arm · Hand · Duck · Go2", amber, 1.9),
    ]
    card_w, card_h, gap = 418, 128, 28
    start_x = (VIDEO_WIDTH - (card_w * 4 + gap * 3)) // 2
    base_y = 338
    for idx, (val, lbl, sub, col, t_in) in enumerate(kpis):
        kk = ease_out_cubic(t, t_in, t_in + 0.65)
        if kk <= 0.01:
            continue
        cx0 = start_x + idx * (card_w + gap)
        cy0 = int(base_y + (1.0 - kk) * 28)
        draw_glass_card(
            canvas,
            (cx0, cy0, cx0 + card_w, cy0 + card_h),
            radius=18,
            fill=(15, 23, 42, int(218 * kk)),
            border=(col[0], col[1], col[2], int(150 * kk)),
            top_glow_rgb=col,
        )
        kd = ImageDraw.Draw(canvas)
        vf = get_font("heavy", 36)
        lf = get_font("demi", 18)
        ssf = get_font("mono", 14)
        kd.text((cx0 + 24, cy0 + 18), val, font=vf, fill=(col[0], col[1], col[2], int(255 * kk)))
        kd.text((cx0 + 24, cy0 + 68), lbl, font=lf, fill=(241, 245, 249, int(245 * kk)))
        kd.text((cx0 + 24, cy0 + 96), sub, font=ssf, fill=(148, 163, 184, int(220 * kk)))

    # Cinematic Studio Hero Viewport below KPI cards (exact 2.44:1 ratio -> edge-to-edge zero bars!)
    k_img = ease_out_cubic(t, 1.5, 2.5)
    if k_img > 0.01:
        zoom = 1.0 + 0.035 * clamp01((t - 1.5) / 5.5)
        iy0 = int(498 + (1.0 - k_img) * 34)
        paste_image_viewport(
            canvas,
            "studio_overview.png",
            (280, iy0, 1640, iy0 + 530),
            zoom=zoom,
            pan_xy=(0.0, 0.0),
            fit="cover",
            radius=22,
            border_rgba=(56, 189, 248, 190),
            caption="HDRI PBR 3D Sim2Real Studio  ·  Franka 7-DOF + Zero-Clipping 5-Finger DexHand + NVIDIA Microduck + Unitree Go2",
            badge=("LIVE 3D STUDIO", cyan),
            alpha=k_img,
        )

    return canvas


# ==============================================================================
# Scene 2: 4-Layer Closed-Loop System Architecture (Interactive Spotlight)
# ==============================================================================

def render_s02_architecture(t: float, tg: float, spec: SceneSpec) -> Image.Image:
    canvas = make_canvas(spec.accent_hex, tg)
    draw_scene_header(canvas, spec.chapter, spec.title, spec.subtitle, spec.accent_hex, t)

    # Left: Crisp academic architecture diagram inside bright paper-card frame
    box = (72, 224, 1280, 1020)
    k_arch = ease_out_cubic(t, 0.15, 0.9)
    paste_image_viewport(
        canvas,
        "system_architecture.png",
        box,
        zoom=1.0,
        fit="contain",
        radius=20,
        border_rgba=(129, 140, 248, 195),
        bg_fill=(255, 255, 255),
        alpha=k_arch,
    )

    # Determine which layer (0..3) is spotlighted right now
    if t < 1.1:
        active_layer = -1
    else:
        active_layer = min(3, int((t - 1.1) // 1.65))

    # Animated highlight band aligned precisely to Layers I-IV inside system_architecture.png
    layer_bands_norm = [
        (0.155, 0.305, "#38BDF8"),
        (0.320, 0.485, "#818CF8"),
        (0.502, 0.680, "#A78BFA"),
        (0.700, 0.870, "#34D399"),
    ]
    if active_layer >= 0:
        bx0, by0, bx1, by1 = box
        bw, bh = bx1 - bx0, by1 - by0
        yn0, yn1, lhex = layer_bands_norm[active_layer]
        col = hex_rgb(lhex)
        ov = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        pulse = 0.78 + 0.22 * math.sin(t * 6.0)
        ry0 = int(by0 + bh * yn0)
        ry1 = int(by0 + bh * yn1)
        od.rounded_rectangle(
            (bx0 + 96, ry0, bx1 - 96, ry1),
            radius=12,
            fill=(col[0], col[1], col[2], int(24 * pulse)),
            outline=(col[0], col[1], col[2], int(235 * pulse)),
            width=4,
        )
        canvas.alpha_composite(ov)

    # Right column: 4 synchronized Layer Inspector Cards
    layers_info = [
        ("LAYER I · OMNI FULL-DUPLEX", "Earlybird-29M (80ms) + Faster-Whisper", "P50 0.024 ms E-Stop · 0.36 ms WS barge-in", "#38BDF8"),
        ("LAYER II · DUAL-SPEED AGENT", "System 1 (<50ms) + System 2 HTN/VLM", "3D Kalman Tracker · Verify-Recover · Memory", "#818CF8"),
        ("LAYER III · JEPA v2 WORLD MODEL", "EMA+VICReg · Roll-BPTT 4×4 · ZT-CTA", "246.3 Hz MPS · 5/5 On-Device Model Hub", "#A78BFA"),
        ("LAYER IV · 4-CHANNEL DAL & SIM2REAL", "Arm · DexHand · Microduck · Unitree Go2", "50 Hz HIL UDP (0.10 ms) · 6 Physics Terrains", "#34D399"),
    ]
    rx0, rx1 = 1312, 1848
    card_h = 184
    gap = 20
    for idx, (head, line1, line2, lhex) in enumerate(layers_info):
        cy0 = 224 + idx * (card_h + gap)
        col = hex_rgb(lhex)
        is_active = idx == active_layer
        kk = ease_out_cubic(t, 0.25 + idx * 0.18, 0.85 + idx * 0.18)
        fill = (20, 32, 58, int(242 * kk)) if is_active else (13, 20, 36, int(195 * kk))
        border = (col[0], col[1], col[2], 245 if is_active else 95)
        draw_glass_card(
            canvas,
            (rx0, cy0, rx1, cy0 + card_h),
            radius=18,
            fill=fill,
            border=border,
            border_w=3 if is_active else 2,
            top_glow_rgb=col if is_active else None,
        )
        d = ImageDraw.Draw(canvas)
        f_tag = get_font("mono_bold", 15)
        f_main = get_font("bold", 22)
        f_sub = get_font("medium", 17)
        d.text((rx0 + 24, cy0 + 22), head, font=f_tag, fill=(col[0], col[1], col[2], int(255 * kk)))
        d.text((rx0 + 24, cy0 + 58), line1, font=f_main, fill=(248, 250, 252, int(255 * kk)))
        d.text((rx0 + 24, cy0 + 98), line2, font=f_sub, fill=(148, 163, 184, int(235 * kk)))

        # Status badge inside active card
        badge_txt = "ACTIVE FOCUS" if is_active else "25–246 Hz CLOSED LOOP"
        draw_pill(
            canvas,
            rx0 + 24,
            cy0 + 134,
            badge_txt,
            col if is_active else (100, 116, 139),
            font_size=13,
            fill_alpha=70 if is_active else 28,
        )

    return canvas


# ==============================================================================
# Scene 3: Omni Full-Duplex Streaming Voice I/O (Programmatic Dual Waveform)
# ==============================================================================

def render_s03_voice_duplex(t: float, tg: float, spec: SceneSpec) -> Image.Image:
    canvas = make_canvas(spec.accent_hex, tg)
    draw_scene_header(canvas, spec.chapter, spec.title, spec.subtitle, spec.accent_hex, t)

    emerald = hex_rgb("#34D399")
    cyan = hex_rgb("#38BDF8")
    rose = hex_rgb("#FB7185")
    amber = hex_rgb("#F59E0B")
    violet = hex_rgb("#A78BFA")

    # Main interactive Full-Duplex Timeline Card
    draw_glass_card(canvas, (72, 224, 1848, 726), radius=22, fill=(11, 18, 34, 226), border=(52, 211, 153, 135), top_glow_rgb=emerald)
    ov = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    # Top labels inside card
    d.text((104, 248), "LIVE FULL-DUPLEX STREAMING TIMELINE (Earlybird-29M 80ms + Faster-Whisper + Adaptive VAD)", font=get_font("mono_bold", 16), fill=(148, 163, 184, 240))
    draw_pill(ov, 1530, 240, "VERIFIED: 25/26 (96.2%)", emerald, font_size=15, fill_alpha=65)

    # 3 Horizontal Tracks:
    # 1) User Speech & ASR Partials (y=360)
    # 2) Arbiter & Safety Gate Events (y=500)
    # 3) Robot Motion & Concurrent TTS (y=635)
    tx0, tx1 = 310, 1796
    tw = tx1 - tx0
    playhead_frac = clamp01(t / 7.2)
    playhead_x = int(tx0 + tw * playhead_frac)

    tracks = [
        (360, "USER AUDIO", "16kHz PCM + VAD", cyan),
        (500, "ARBITER GATE", "Negation + Echo Guard", amber),
        (635, "ROBOT & TTS", "25Hz Arm + 16kHz TTS", emerald),
    ]
    for cy, lbl, sub, col in tracks:
        d.text((104, cy - 22), lbl, font=get_font("bold", 18), fill=(col[0], col[1], col[2], 245))
        d.text((104, cy + 4), sub, font=get_font("mono", 13), fill=(148, 163, 184, 215))
        d.line((tx0, cy, tx1, cy), fill=(51, 65, 85, 170), width=2)

    # Draw animated synthetic waveform on Track 1 (3 speech bursts)
    bursts = [
        (0.06, 0.28, cyan, '"Put red mug on B..."', "NEW_TASK -> Pick & Place"),
        (0.36, 0.56, emerald, '"Don\'t stop! Keep moving"', "NEGATION GUARD -> Busy=True"),
        (0.66, 0.84, rose, '"STOP!" (mid-utterance)', "HARD_STOP -> 0.36 ms WS RTT"),
    ]
    for b_idx, (f0, f1, bcol, utter, result_txt) in enumerate(bursts):
        bx0 = int(tx0 + tw * f0)
        bx1 = int(tx0 + tw * f1)
        vis_end = min(bx1, playhead_x)
        if vis_end > bx0:
            # Waveform bars
            for x in range(bx0, vis_end, 6):
                u = (x - bx0) / max(1, bx1 - bx0)
                env = math.sin(math.pi * u) ** 0.7
                amp = (16 + 26 * abs(math.sin(x * 0.13 + tg * 5.0 + b_idx))) * env
                d.line((x, 360 - amp, x, 360 + amp), fill=(bcol[0], bcol[1], bcol[2], 230), width=3)
            # Utterance callout pill above track 1
            draw_pill(ov, bx0, 294, utter, bcol, font_size=15, fill_alpha=60)
            # Arbiter event block on track 2
            if playhead_frac > f0 + 0.04:
                k_ev = ease_out_cubic(playhead_frac, f0 + 0.04, f0 + 0.14)
                ev_w = int(round((bx1 - bx0 + 75) * k_ev))
                d.rounded_rectangle(
                    (bx0, 474, bx0 + max(18, ev_w), 526),
                    radius=10,
                    fill=(bcol[0], bcol[1], bcol[2], 52),
                    outline=(bcol[0], bcol[1], bcol[2], 225),
                    width=2,
                )
                if k_ev > 0.45:
                    d.text((bx0 + 12, 490), result_txt, font=get_font("mono_bold", 14), fill=(248, 250, 252, int(255 * k_ev)))

    # Track 3: Smooth Robot Motion Velocity Curve (stops cleanly on HARD_STOP at 0.69!)
    stop_frac = 0.69
    pts_vel = []
    for x in range(tx0, max(tx0 + 2, playhead_x), 4):
        f = (x - tx0) / tw
        if f < 0.09:
            v = 0.0
        elif f < stop_frac:
            v = 0.68 + 0.18 * math.sin(f * 26.0)
        else:
            v = 0.68 * math.exp(-(f - stop_frac) * 95.0)
        py = int(668 - v * 58)
        pts_vel.append((x, py))
    if len(pts_vel) > 2:
        d.line(pts_vel, fill=(emerald[0], emerald[1], emerald[2], 240), width=4)

    # Highlight HARD_STOP vertical marker once playhead passes 0.69 (starts below top speech pill!)
    if playhead_frac >= stop_frac:
        sx = int(tx0 + tw * stop_frac)
        d.line((sx, 336, sx, 684), fill=(rose[0], rose[1], rose[2], 205), width=3)
        draw_pill(ov, sx - 135, 676, "E-STOP CLAMPED (0.0% FRAGILE DROP)", rose, font_size=13, fill_alpha=180, text_color=(255, 255, 255, 255))

    # Moving playhead line
    d.line((playhead_x, 286, playhead_x, 696), fill=(248, 250, 252, 210), width=2)
    d.ellipse((playhead_x - 6, 280, playhead_x + 6, 292), fill=(248, 250, 252, 255))

    canvas.alpha_composite(ov)

    # Bottom 6-Pillar Voice Duplex Benchmark Cards (V1..V6)
    pillars = [
        ("V1 · ADAPTIVE VAD", "5 / 5", "100%", "320ms pre-roll · Double-talk", cyan),
        ("V2 · LIVE /WS ASR", "5 / 6", "83.3%", "Earlybird EN + Whisper ZH", violet),
        ("V3 · NEGATION & ECHO", "5 / 5", "100%", "Self-TTS echo suppressed", emerald),
        ("V4 · BARGE-IN CANCEL", "4 / 4", "100%", "0.36ms RTT · gen_id safe", rose),
        ("V5 · CONCURRENT Q&A", "3 / 3", "100%", "Multi-embodiment voice mux", amber),
        ("V6 · 16kHz TTS & RT", "3 / 3", "100%", "LRU 0.01ms · ASR verified", emerald),
    ]
    cw, ch, gap = 280, 260, 19
    sx = 72
    by = 758
    for i, (pname, frac_s, pct_s, desc, col) in enumerate(pillars):
        kk = ease_out_cubic(t, 0.9 + i * 0.25, 1.55 + i * 0.25)
        if kk <= 0.01:
            continue
        x0 = sx + i * (cw + gap)
        y0 = int(by + (1.0 - kk) * 26)
        draw_glass_card(
            canvas,
            (x0, y0, x0 + cw, y0 + ch),
            radius=18,
            fill=(15, 23, 42, int(222 * kk)),
            border=(col[0], col[1], col[2], int(155 * kk)),
            top_glow_rgb=col,
        )
        cd = ImageDraw.Draw(canvas)
        cd.text((x0 + 20, y0 + 22), pname, font=get_font("mono_bold", 14), fill=(col[0], col[1], col[2], int(255 * kk)))
        cd.text((x0 + 20, y0 + 62), pct_s, font=get_font("heavy", 44), fill=(248, 250, 252, int(255 * kk)))
        cd.text((x0 + 20, y0 + 124), f"PASS: {frac_s}", font=get_font("mono_bold", 16), fill=(203, 213, 225, int(235 * kk)))
        cd.text((x0 + 20, y0 + 162), desc, font=get_font("medium", 16), fill=(148, 163, 184, int(225 * kk)))
        # Animated progress bar at bottom of card
        pct_val = float(pct_s.rstrip("%")) / 100.0
        cd.rounded_rectangle((x0 + 20, y0 + 218, x0 + cw - 20, y0 + 228), radius=5, fill=(30, 41, 59, 220))
        bw_fill = int(round((cw - 40) * pct_val * kk))
        cd.rounded_rectangle((x0 + 20, y0 + 218, x0 + 20 + max(8, bw_fill), y0 + 228), radius=5, fill=(col[0], col[1], col[2], 245))

    return canvas


# ==============================================================================
# Scene 4: Kinesis-JEPA v2 World Model & Robust Visual-Invariance Retraining
# ==============================================================================

def render_s04_jepa_v2(t: float, tg: float, spec: SceneSpec) -> Image.Image:
    canvas = make_canvas(spec.accent_hex, tg)
    draw_scene_header(canvas, spec.chapter, spec.title, spec.subtitle, spec.accent_hex, t)

    violet = hex_rgb("#A78BFA")
    cyan = hex_rgb("#38BDF8")
    emerald = hex_rgb("#34D399")
    amber = hex_rgb("#F59E0B")
    slate = hex_rgb("#64748B")

    # Left Card: Controlled 4-Model Ablation + Promoted Robust Model Bar Chart
    draw_glass_card(canvas, (72, 224, 1140, 1020), radius=22, fill=(13, 20, 38, 228), border=(167, 139, 250, 155), top_glow_rgb=violet)
    d = ImageDraw.Draw(canvas)
    d.text((104, 248), "CONTROLLED 4-MODEL ABLATION & DOMAIN-RANDOMIZED ROBUST RETRAINING", font=get_font("mono_bold", 16), fill=(196, 181, 253, 245))

    # Legend
    legend = [
        ("M0 Linear", slate),
        ("M1 Roll-JEPA", amber),
        ("M2 ZT-CTA", cyan),
        ("M3 JEPA v2", violet),
        ("M3 Robust (Promoted)", emerald),
    ]
    lx = 104
    for lname, lcol in legend:
        d.rounded_rectangle((lx, 286, lx + 16, 302), radius=4, fill=(lcol[0], lcol[1], lcol[2], 245))
        d.text((lx + 24, 284), lname, font=get_font("demi", 16), fill=(226, 232, 240, 240))
        lb = d.textbbox((0, 0), lname, font=get_font("demi", 16))
        lx += (lb[2] - lb[0]) + 46

    # 4 Metric Groups (Horizontal Grouped Bars — super clear, zero missing glyphs!)
    groups = [
        ("16-Step Rollout Cosine  cos(t+16)  (Higher Better)", [(0.5625, "0.563", slate), (0.9561, "0.956", amber), (0.8837, "0.884", cyan), (0.9751, "0.975", violet), (0.9758, "0.976", emerald)], 1.0),
        ("Latent Effective Rank  (Anti-Collapse, Higher Better)", [(0.0, "fixed", slate), (4.48, "4.48 (collapse!)", amber), (7.01, "7.01", cyan), (19.87, "19.87", violet), (24.95, "24.95 (5.6x M1)", emerald)], 28.0),
        ("Live Surprise ROC-AUC  (Teleport + Slip, Higher Better)", [(0.7517, "0.752", slate), (0.9756, "0.976", amber), (0.9601, "0.960", cyan), (0.9224, "0.922", violet), (0.9976, "0.9976 *", emerald)], 1.0),
        ("Zero-Shot Opposite Verb Reversal  (Higher Better)", [(0.0, "0.0%", slate), (0.0, "0.0%", amber), (16.7, "16.7%", cyan), (50.0, "50.0%", violet), (58.3, "58.3% *", emerald)], 65.0),
    ]
    bar_x0 = 112
    bar_max_w = 780
    gy = 336
    for g_idx, (gtitle, items, vmax) in enumerate(groups):
        k_g = ease_out_cubic(t, 0.4 + g_idx * 0.55, 1.35 + g_idx * 0.55)
        d.text((bar_x0, gy), gtitle, font=get_font("bold", 20), fill=(241, 245, 249, int(250 * clamp01(k_g * 1.4))))
        ry = gy + 32
        for b_idx, (val, lbl, col) in enumerate(items):
            d.rounded_rectangle((bar_x0, ry, bar_x0 + bar_max_w, ry + 18), radius=6, fill=(24, 34, 54, 210))
            frac = clamp01((val / vmax) * k_g)
            bw = int(round(bar_max_w * frac))
            if bw > 4:
                d.rounded_rectangle((bar_x0, ry, bar_x0 + bw, ry + 18), radius=6, fill=(col[0], col[1], col[2], 242 if b_idx == 4 else 210))
            val_col = (col[0], col[1], col[2], 255) if b_idx == 4 else (203, 213, 225, 225)
            d.text((bar_x0 + bar_max_w + 16, ry - 1), lbl, font=get_font("mono_bold", 15), fill=val_col)
            ry += 25
        gy += 168

    # Right Top: Dual-View MuJoCo LIBERO Frames (Zero Privileged 3D Coords!)
    draw_glass_card(canvas, (1168, 224, 1848, 636), radius=22, fill=(13, 20, 38, 226), border=(56, 189, 248, 145), top_glow_rgb=cyan)
    d = ImageDraw.Draw(canvas)
    d.text((1194, 246), "PURE-VISUAL CLOSED-LOOP LIBERO (ZERO 3D COORDS)", font=get_font("mono_bold", 15), fill=(125, 211, 252, 245))

    k_f = ease_out_cubic(t, 1.2, 2.2)
    frames = [
        ("libero_libero_spatial_exo.png", (1194, 282, 1510, 444), "Spatial · Exo RGB"),
        ("libero_libero_spatial_wrist.png", (1526, 282, 1822, 444), "Spatial · Wrist RGB"),
        ("libero_libero_object_exo.png", (1194, 458, 1510, 616), "Object · Exo RGB"),
        ("libero_libero_object_wrist.png", (1526, 458, 1822, 616), "Object · Wrist RGB"),
    ]
    for asset, fbox, cap in frames:
        paste_image_viewport(canvas, asset, fbox, zoom=1.02 + 0.04 * clamp01(t / 9.0), radius=12, caption=cap, alpha=k_f)

    # Right Bottom: Blackout-Resilient Zero-Degradation Highlight Card
    k_b = ease_out_cubic(t, 2.6, 3.6)
    draw_glass_card(canvas, (1168, 662, 1848, 1020), radius=22, fill=(11, 28, 36, int(235 * k_b)), border=(52, 211, 153, int(210 * k_b)), top_glow_rgb=emerald)
    d = ImageDraw.Draw(canvas)
    d.text((1196, 686), "BLACKOUT & CORRUPTION RESILIENCE (PILLAR 4B)", font=get_font("mono_bold", 15), fill=(52, 211, 153, int(255 * k_b)))
    d.text((1196, 720), "0.0 pp Drop Under 20% Camera Blackout", font=get_font("bold", 28), fill=(248, 250, 252, int(255 * k_b)))
    d.text((1196, 758), "+ σ=18 pixel noise + random dark occlusion cutouts", font=get_font("medium", 18), fill=(148, 163, 184, int(235 * k_b)))

    # 3 Big Metric Boxes inside Right Bottom Card (Menlo renders → crisply!)
    m_items = [
        ("Clean LIBERO", "25.0% → 37.5%", emerald),
        ("Corrupted LIBERO", "0.0% → 37.5%", emerald),
        ("Inference Rate", "4.06ms · 246Hz", cyan),
    ]
    mx = 1196
    for m_lbl, m_val, m_col in m_items:
        draw_glass_card(canvas, (mx, 808, mx + 200, 916), radius=14, fill=(15, 23, 42, int(225 * k_b)), border=(m_col[0], m_col[1], m_col[2], int(150 * k_b)))
        md = ImageDraw.Draw(canvas)
        md.text((mx + 14, 822), m_lbl, font=get_font("mono", 13), fill=(148, 163, 184, int(235 * k_b)))
        md.text((mx + 14, 858), m_val, font=get_font("mono_bold", 19), fill=(m_col[0], m_col[1], m_col[2], int(255 * k_b)))
        mx += 214

    d.text((1196, 944), "Mean Visual Surprise under corruption: 0.5110 → 0.2748 (-46.2%)", font=get_font("mono_bold", 16), fill=(167, 243, 208, int(240 * k_b)))
    d.text((1196, 974), "Latent Coasting + Pause-Retry · strict=True 5.93M checkpoint", font=get_font("mono", 15), fill=(148, 163, 184, int(220 * k_b)))

    return canvas


# ==============================================================================
# Scene 5: 4-Channel Multi-Embodiment Hardware Bus
# ==============================================================================

def render_s05_multi_embodiment(t: float, tg: float, spec: SceneSpec) -> Image.Image:
    canvas = make_canvas(spec.accent_hex, tg)
    draw_scene_header(canvas, spec.chapter, spec.title, spec.subtitle, spec.accent_hex, t)

    amber = hex_rgb("#F59E0B")
    cyan = hex_rgb("#38BDF8")
    emerald = hex_rgb("#34D399")
    violet = hex_rgb("#A78BFA")

    # Left Top: Zero-Clipping 5-Finger DexHand x Microduck
    k1 = ease_out_cubic(t, 0.2, 1.1)
    paste_image_viewport(
        canvas,
        "dexhand_microduck_closeup.png",
        (72, 224, 1080, 560),
        zoom=1.02 + 0.06 * clamp01(t / 9.0),
        pan_xy=(-0.15 + 0.30 * clamp01(t / 9.0), 0.0),
        radius=20,
        border_rgba=(56, 189, 248, 185),
        caption="Ch-1 Franka 7-DOF + Ch-2 Zero-Clipping 5-Finger DexHand (9 Semantic Gestures · Inspire / LEAP / Dex3)",
        badge=("CH-1 ARM  +  CH-2 DEXHAND", cyan),
        alpha=k1,
    )

    # Left Bottom: Unitree Go2 Official 12-DOF CAD
    k2 = ease_out_cubic(t, 0.8, 1.7)
    paste_image_viewport(
        canvas,
        "unitree_go2_hero.png",
        (72, 584, 1080, 910),
        zoom=1.02 + 0.06 * clamp01((t - 0.5) / 8.5),
        pan_xy=(0.15 - 0.30 * clamp01((t - 0.5) / 8.5), 0.0),
        radius=20,
        border_rgba=(52, 211, 153, 185),
        caption="Ch-4 Unitree Go2 Official 12-DOF CAD (196k tris · 4D LiDAR L1 · Analytic Leg IK · DDS-UDP)",
        badge=("CH-4 UNITREE GO2 / B2", emerald),
        alpha=k2,
    )

    # Right Hero: Official Pollen / NVIDIA Microduck 4 Colorways (1280x960 = 4:3 -> fits right box!)
    k3 = ease_out_cubic(t, 0.5, 1.4)
    paste_image_viewport(
        canvas,
        "microduck_4colorways.png",
        (1108, 224, 1848, 910),
        zoom=1.0 + 0.05 * clamp01(t / 9.0),
        fit="cover",
        radius=20,
        border_rgba=(245, 158, 11, 195),
        caption="Ch-3 Official Microduck 15-DOF CAD (107k tris · 4 Colorways)",
        badge=("CH-3 MICRODUCK 15-DOF", amber),
        alpha=k3,
    )

    # Bottom Synchronized 4-Channel HIL Telemetry Strip
    k_bus = ease_out_cubic(t, 1.6, 2.4)
    draw_glass_card(canvas, (72, 932, 1848, 1024), radius=16, fill=(13, 21, 38, int(235 * k_bus)), border=(245, 158, 11, int(170 * k_bus)))
    d = ImageDraw.Draw(canvas)
    channels = [
        ("CH-1 ARM", "udp://:9100 · Franka/SO-100/UR5e", cyan),
        ("CH-2 DEXHAND", "udp://:9205 · Inspire/LEAP/Dex3", violet),
        ("CH-3 MICRODUCK", "udp://:9200 · 15-DOF STS3215", amber),
        ("CH-4 UNITREE GO2", "udp://:9215 · SDK2 DDS 12-DOF", emerald),
    ]
    cx = 96
    for cname, cdesc, ccol in channels:
        # Animated live heartbeat dot
        pulse = 0.55 + 0.45 * math.sin(tg * 6.0 + cx * 0.01)
        d.ellipse((cx, 968, cx + 12, 980), fill=(ccol[0], ccol[1], ccol[2], int(255 * pulse * k_bus)))
        d.text((cx + 22, 950), cname, font=get_font("mono_bold", 15), fill=(ccol[0], ccol[1], ccol[2], int(255 * k_bus)))
        d.text((cx + 22, 976), cdesc, font=get_font("mono", 13), fill=(203, 213, 225, int(235 * k_bus)))
        cx += 432

    return canvas


# ==============================================================================
# Scene 6: 6 Analytically Synchronized Real-World Terrains
# ==============================================================================

def render_s06_terrains(t: float, tg: float, spec: SceneSpec) -> Image.Image:
    canvas = make_canvas(spec.accent_hex, tg)
    draw_scene_header(canvas, spec.chapter, spec.title, spec.subtitle, spec.accent_hex, t)

    sky = hex_rgb("#0EA5E9")
    emerald = hex_rgb("#34D399")
    amber = hex_rgb("#F59E0B")
    violet = hex_rgb("#A78BFA")

    # Cinema Panorama Viewport for terrains_6worlds.png (1920x720 = 2.67:1 -> 1776x630 fits ultra cleanly!)
    k_img = ease_out_cubic(t, 0.15, 0.95)
    t_box = (72, 224, 1848, 846)
    zoom = 1.0 + 0.045 * math.sin(clamp01(t / 7.0) * math.pi)
    paste_image_viewport(
        canvas,
        "terrains_6worlds.png",
        t_box,
        zoom=zoom,
        fit="cover",
        radius=22,
        border_rgba=(14, 165, 233, 195),
        alpha=k_img,
    )

    # Animated sweeping highlight box across the 3x2 terrain collage!
    active_idx = min(5, int(clamp01((t - 0.5) / 6.0) * 6.0))
    terrains = [
        ("01 · Optical Lab", "Flat precision · μ = 0.85", 0, 0, sky),
        ("02 · Stairs & 15° Ramp", "4-step riser + ramp h(x,y)", 1, 0, amber),
        ("03 · Rough Rocky Gravel", "Stochastic boulder heightfield", 2, 0, violet),
        ("04 · Logistics Warehouse", "Pallet lanes · μ = 0.78", 0, 1, sky),
        ("05 · Home Oak Kitchen", "Domestic counter & parquet", 1, 1, emerald),
        ("06 · Urban Grass Park", "Compliant lawn · μ = 0.68", 2, 1, emerald),
    ]
    bx0, by0, bx1, by1 = t_box
    cell_w = (bx1 - bx0) / 3.0
    cell_h = (by1 - by0) / 2.0
    if t >= 0.5:
        t_name, t_desc, col_i, row_i, t_col = terrains[active_idx]
        ov = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        hx0 = int(bx0 + col_i * cell_w + 8)
        hy0 = int(by0 + row_i * cell_h + 8)
        hx1 = int(bx0 + (col_i + 1) * cell_w - 8)
        hy1 = int(by0 + (row_i + 1) * cell_h - 8)
        od.rounded_rectangle((hx0, hy0, hx1, hy1), radius=14, outline=(t_col[0], t_col[1], t_col[2], 245), width=4)
        draw_pill(ov, hx0 + 14, hy0 + 14, f"ACTIVE ARENA: {t_name}", t_col, font_size=14, fill_alpha=185, text_color=(255, 255, 255, 255))
        canvas.alpha_composite(ov)

    # Bottom 6-Card Terrain Selector Strip
    cw, ch, gap = 280, 146, 19
    by = 874
    for i, (t_name, t_desc, _, _, t_col) in enumerate(terrains):
        is_act = (i == active_idx) and (t >= 0.5)
        kk = ease_out_cubic(t, 0.3 + i * 0.12, 0.9 + i * 0.12)
        x0 = 72 + i * (cw + gap)
        draw_glass_card(
            canvas,
            (x0, by, x0 + cw, by + ch),
            radius=16,
            fill=(18, 32, 56, int(242 * kk)) if is_act else (12, 19, 34, int(205 * kk)),
            border=(t_col[0], t_col[1], t_col[2], 245 if is_act else 90),
            border_w=3 if is_act else 2,
            top_glow_rgb=t_col if is_act else None,
        )
        d = ImageDraw.Draw(canvas)
        d.text((x0 + 18, by + 22), t_name, font=get_font("bold", 17), fill=(248, 250, 252, int(255 * kk)))
        d.text((x0 + 18, by + 58), t_desc, font=get_font("medium", 15), fill=(148, 163, 184, int(235 * kk)))
        status_txt = "h(x,y) SYNCED" if is_act else "ONE-CLICK /v1/terrain"
        d.text((x0 + 18, by + 102), status_txt, font=get_font("mono_bold", 13), fill=(t_col[0], t_col[1], t_col[2], int(245 * kk)))

    return canvas


# ==============================================================================
# Scene 7: 99-Task Official MuJoCo + Adversarial & Noisy-Sensor Stress Bench
# ==============================================================================

def render_s07_benchmarks(t: float, tg: float, spec: SceneSpec) -> Image.Image:
    canvas = make_canvas(spec.accent_hex, tg)
    draw_scene_header(canvas, spec.chapter, spec.title, spec.subtitle, spec.accent_hex, t)

    emerald = hex_rgb("#10B981")
    cyan = hex_rgb("#38BDF8")
    violet = hex_rgb("#A78BFA")
    amber = hex_rgb("#F59E0B")
    rose = hex_rgb("#FB7185")

    # LEFT PANEL: Official 99-Task MuJoCo Suite (v1 -> v4)
    draw_glass_card(canvas, (72, 224, 944, 1020), radius=22, fill=(13, 21, 38, 228), border=(16, 185, 129, 155), top_glow_rgb=emerald)
    d = ImageDraw.Draw(canvas)
    d.text((104, 248), "OFFICIAL 99-TASK MUJOCO BENCHMARKS (ZERO-SHOT)", font=get_font("mono_bold", 16), fill=(52, 211, 153, 245))
    d.text((104, 276), "99 / 99 Tasks Solved", font=get_font("heavy", 36), fill=(248, 250, 252, 255))
    d.text((104, 322), "239 / 247 episodes (96.8%)  ·  93 perfect task scores", font=get_font("mono_bold", 16), fill=(110, 231, 183, 245))

    suites = [
        ("Official LIBERO (40 BDDL)", 27.5, 100.0, "40/40 (100%)", emerald),
        ("FrankaKitchen-v1 (4 subtasks)", 25.0, 100.0, "4.0/4.0 (100%)", emerald),
        ("Meta-World MT50 (150 eps)", 57.3, 97.3, "50/50 (97.3%)", cyan),
        ("Gymnasium Fetch (40 eps)", 87.5, 92.5, "37/40 (92.5%)", cyan),
        ("robosuite v1.4.1 Panda", 41.7, 91.7, "4/4 (91.7%)", violet),
    ]
    sy = 362
    for idx, (sname, v1, v4, vtag, col) in enumerate(suites):
        kk = ease_out_cubic(t, 0.35 + idx * 0.25, 1.35 + idx * 0.25)
        d.text((104, sy), sname, font=get_font("demi", 18), fill=(226, 232, 240, 245))
        vf = get_font("mono_bold", 16)
        vw_t = d.textbbox((0, 0), vtag, font=vf)[2]
        d.text((900 - vw_t, sy), vtag, font=vf, fill=(col[0], col[1], col[2], 255))
        bx0, bw = 104, 796
        d.rounded_rectangle((bx0, sy + 27, bx0 + bw, sy + 44), radius=7, fill=(24, 34, 54, 220))
        w1 = int(round(bw * (v1 / 100.0) * kk))
        w4 = int(round(bw * (v4 / 100.0) * kk))
        if w4 > 6:
            d.rounded_rectangle((bx0, sy + 27, bx0 + w4, sy + 44), radius=7, fill=(col[0], col[1], col[2], 235))
        if w1 > 4:
            d.rounded_rectangle((bx0, sy + 27, bx0 + w1, sy + 44), radius=7, fill=(100, 116, 139, 175))
        sy += 65

    # Compact Dual Visual Inset inside Left Panel Bottom (contain preserves all MuJoCo panels!)
    k_in = ease_out_cubic(t, 1.4, 2.3)
    paste_image_viewport(canvas, "benchmark_workbench.png", (104, 704, 494, 994), fit="contain", bg_fill=(10, 15, 28), radius=14, caption="Online /#benchmarks Workbench", alpha=k_in)
    paste_image_viewport(canvas, "mujoco_dualview_collage.png", (512, 704, 912, 994), fit="contain", bg_fill=(10, 15, 28), radius=14, caption="MuJoCo Dual-View Closed-Loop", alpha=k_in)

    # RIGHT PANEL: Adversarial & Noisy-Sensor Monte Carlo Stress Bench (Unchanged Harness!)
    draw_glass_card(canvas, (976, 224, 1848, 1020), radius=22, fill=(13, 21, 38, 228), border=(56, 189, 248, 155), top_glow_rgb=cyan)
    d = ImageDraw.Draw(canvas)
    d.text((1008, 248), "ADVERSARIAL & NOISY-SENSOR STRESS BENCH (UNCHANGED HARNESS)", font=get_font("mono_bold", 15), fill=(125, 211, 252, 245))
    d.text((1008, 276), "3-Stage Hardening Progression", font=get_font("heavy", 36), fill=(248, 250, 252, 255))
    d.text((1008, 322), "Baseline  →  Round 1 (P0-P2)  →  Round 2 Final (18/18 Zero Regression)", font=get_font("mono_bold", 15), fill=(148, 163, 184, 240))

    stress_rows = [
        ("Pillar 1 · Noisy Sensor Avg (σ=1.5–3.5cm)", 35.0, 91.7, "35.0% → 91.7% (+56.7 pp)", emerald),
        ("Pillar 1 · Hard-Dropout KeyError Rate (Lower Better)", 90.0, 0.0, "90.0% → 0.0% (-90.0 pp)", cyan),
        ("Pillar 3 · 100-Round Chaos Strict SR", 33.0, 71.0, "33.0% → 71.0% (+38.0 pp)", emerald),
        ("Pillar 4B · JEPA v2 Corrupted LIBERO", 0.0, 37.5, "0.0% → 37.5% (Matches Clean)", violet),
    ]
    ry = 362
    for idx, (rname, b0, b2, rdelta, col) in enumerate(stress_rows):
        kk = ease_out_cubic(t, 1.0 + idx * 0.4, 2.1 + idx * 0.4)
        d.text((1008, ry), rname, font=get_font("demi", 18), fill=(226, 232, 240, 245))
        rf = get_font("mono_bold", 15)
        rw_t = d.textbbox((0, 0), rdelta, font=rf)[2]
        d.text((1812 - rw_t, ry), rdelta, font=rf, fill=(col[0], col[1], col[2], 255))
        bx0, bw = 1008, 804
        d.rounded_rectangle((bx0, ry + 28, bx0 + bw, ry + 40), radius=5, fill=(24, 34, 54, 210))
        wb0 = int(round(bw * (b0 / 100.0) * kk))
        if wb0 > 4:
            d.rounded_rectangle((bx0, ry + 28, bx0 + wb0, ry + 40), radius=5, fill=(rose[0], rose[1], rose[2], 175))
        d.rounded_rectangle((bx0, ry + 45, bx0 + bw, ry + 61), radius=6, fill=(24, 34, 54, 220))
        wb2 = int(round(bw * (b2 / 100.0) * kk))
        if wb2 > 4:
            d.rounded_rectangle((bx0, ry + 45, bx0 + wb2, ry + 61), radius=6, fill=(col[0], col[1], col[2], 245))
        else:
            d.text((bx0 + 10, ry + 44), "0.0% ZERO CRASHES", font=get_font("mono_bold", 13), fill=(col[0], col[1], col[2], 255))
        ry += 85

    # Triple Zero-Safety-Violation Trophy Banner inside Right Panel Bottom
    k_z = ease_out_cubic(t, 3.2, 4.3)
    draw_glass_card(canvas, (1008, 720, 1816, 994), radius=18, fill=(10, 30, 32, int(238 * k_z)), border=(52, 211, 153, int(215 * k_z)), top_glow_rgb=emerald)
    d = ImageDraw.Draw(canvas)
    d.text((1036, 744), "100-ROUND CHAOS SAFETY VERIFICATION — ZERO VIOLATIONS", font=get_font("mono_bold", 15), fill=(52, 211, 153, int(255 * k_z)))

    zeros = [
        ("Arm & Microduck\nCollisions", "22.0% →", "0.0%", "(0 / 100)"),
        ("High-Speed Obs\nPenetrations", "21.0% →", "0.0%", "(0 / 100)"),
        ("Crowded-Zone\nOverlaps", "31.0% →", "0.0%", "(0 / 100)"),
    ]
    zx = 1036
    for zlbl, zold, znew, zsub in zeros:
        draw_glass_card(canvas, (zx, 786, zx + 240, 968), radius=14, fill=(15, 23, 42, int(225 * k_z)), border=(52, 211, 153, int(145 * k_z)))
        zd = ImageDraw.Draw(canvas)
        zd.multiline_text((zx + 18, 800), zlbl, font=get_font("demi", 16), fill=(203, 213, 225, int(245 * k_z)), spacing=4)
        zd.text((zx + 18, 856), zold, font=get_font("mono", 15), fill=(251, 113, 133, int(220 * k_z)))
        zd.text((zx + 96, 846), znew, font=get_font("heavy", 36), fill=(52, 211, 153, int(255 * k_z)))
        zd.text((zx + 18, 922), zsub, font=get_font("mono_bold", 15), fill=(148, 163, 184, int(230 * k_z)))
        zx += 256

    return canvas


# ==============================================================================
# Scene 8: Open-Source Outro & Quick Start
# ==============================================================================

def render_s08_outro(t: float, tg: float, spec: SceneSpec) -> Image.Image:
    canvas = make_canvas(spec.accent_hex, tg)
    ov = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    cyan = hex_rgb("#38BDF8")
    violet = hex_rgb("#818CF8")
    emerald = hex_rgb("#34D399")

    k1 = ease_out_quint(t, 0.1, 1.0)
    tf = get_font("heavy", 98)
    title = "KINESIS"
    tb = d.textbbox((0, 0), title, font=tf)
    d.text(((VIDEO_WIDTH - (tb[2] - tb[0])) // 2, int(145 + (1 - k1) * 28)), title, font=tf, fill=(248, 250, 252, int(255 * k1)))

    sf = get_font("demi", 28)
    sub = "Real-Time Full-Duplex World-Model Robot-Using Agent"
    sb = d.textbbox((0, 0), sub, font=sf)
    d.text(((VIDEO_WIDTH - (sb[2] - sb[0])) // 2, int(272 + (1 - k1) * 18)), sub, font=sf, fill=(148, 163, 184, int(245 * k1)))
    canvas.alpha_composite(ov)

    # Terminal Quick-Start Code Card
    k_term = ease_out_cubic(t, 0.6, 1.5)
    draw_glass_card(canvas, (380, 360, 1540, 690), radius=22, fill=(9, 14, 27, int(242 * k_term)), border=(56, 189, 248, int(175 * k_term)), top_glow_rgb=cyan)
    d = ImageDraw.Draw(canvas)
    # macOS window dots
    for i, c in enumerate([(251, 113, 133), (251, 191, 36), (52, 211, 153)]):
        d.ellipse((412 + i * 24, 386, 426 + i * 24, 400), fill=(c[0], c[1], c[2], int(235 * k_term)))
    d.text((504, 384), "quickstart — bash", font=get_font("mono", 15), fill=(148, 163, 184, int(215 * k_term)))
    d.line((382, 418, 1538, 418), fill=(30, 41, 59, int(220 * k_term)), width=2)

    lines = [
        ("$ git clone https://github.com/isLinXu/Kinesis.git && cd Kinesis", 0.9, cyan),
        ("$ pip install -r requirements.txt && ./run.sh", 1.5, emerald),
        ("# -> 3D Embodied Studio:    http://127.0.0.1:8790", 2.1, (148, 163, 184)),
        ("# -> 99-Task MuJoCo Lab:    http://127.0.0.1:8790/#benchmarks", 2.5, (148, 163, 184)),
        ("# -> Regenerate this video: python3 -m tools.code2video.pipeline", 2.9, violet),
    ]
    ly = 446
    for text, t_start, col in lines:
        prog = clamp01((t - t_start) / 0.65)
        if prog > 0.0:
            n_chars = int(round(len(text) * prog))
            shown = text[:n_chars] + ("▋" if 0.05 < prog < 0.98 else "")
            d.text((416, ly), shown, font=get_font("mono_bold", 21), fill=(col[0], col[1], col[2], 250))
        ly += 44

    # Footer Links Pills
    k_links = ease_out_cubic(t, 2.2, 3.1)
    if k_links > 0.01:
        pills = [
            ("GitHub: github.com/isLinXu/Kinesis", cyan),
            ("Project Page: islinxu.github.io/Kinesis", violet),
            ("License: Apache 2.0", emerald),
        ]
        # Center pills cleanly
        f_p = get_font("mono_bold", 17)
        tmp = ImageDraw.Draw(canvas)
        widths = [tmp.textbbox((0, 0), txt, font=f_p)[2] + 38 for txt, _ in pills]
        total_w = sum(widths) + 26 * (len(pills) - 1)
        px = (VIDEO_WIDTH - total_w) // 2
        for (txt, col), w in zip(pills, widths):
            draw_pill(canvas, px, int(744 + (1 - k_links) * 20), txt, col, font_size=17, fill_alpha=int(55 * k_links))
            px += w + 26

    # Subtle Code2Video attribution
    k_c2v = ease_out_cubic(t, 2.8, 3.6)
    cf = get_font("mono", 16)
    ctxt = "Programmatically synthesized via Kinesis Code2Video  (Planner → Coder → Visual Critic)"
    cb = d.textbbox((0, 0), ctxt, font=cf)
    d.text(((VIDEO_WIDTH - (cb[2] - cb[0])) // 2, 838), ctxt, font=cf, fill=(100, 116, 139, int(230 * k_c2v)))

    return canvas


SCENE_RENDERERS: Dict[str, Callable[[float, float, SceneSpec], Image.Image]] = {
    "s01_hero": render_s01_hero,
    "s02_architecture": render_s02_architecture,
    "s03_voice_duplex": render_s03_voice_duplex,
    "s04_jepa_v2": render_s04_jepa_v2,
    "s05_multi_embodiment": render_s05_multi_embodiment,
    "s06_terrains": render_s06_terrains,
    "s07_benchmarks": render_s07_benchmarks,
    "s08_outro": render_s08_outro,
}
