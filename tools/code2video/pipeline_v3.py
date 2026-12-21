"""Edit four fresh CDP captures into a narrated close-up cut and a full UI reel.
Run python -m tools.code2video.record_workbench first. Requires macOS (fonts, say).
"""
import json
import subprocess
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

from .voiceover_engine import mix_narrated_soundtrack

OUT = Path(__file__).resolve().parent / 'out'
ASSETS = OUT.parents[2] / 'docs/assets'
CLIPS = OUT / 'clips'
FF = imageio_ffmpeg.get_ffmpeg_exe()
DURATIONS = [11.5, 11.5, 15, 14]
CUES = [
    (0.25, 'Kinesis. A robotics workbench for changing plans.'),
    (4.3, 'First, the arm reaches for the red mug.'),
    (7.6, 'Wait. Take the green bottle instead.'),
    (11.1, 'Watch the wrist camera as the target changes.'),
    (15.9, 'Now the mug moves, and an obstacle enters the workspace.'),
    (21.1, 'Compare the planned path with what the two cameras see.'),
    (27.2, 'Switch from the arm to a five fingered hand.'),
    (31.2, 'Meet Microduck, the desktop robot.'),
    (35.1, 'Then follow the quadruped across different terrain.'),
    (42.4, 'Open the benchmark lab and select a saved run.'),
    (47.1, 'The two views show the same action from different angles.'),
    (51.8, 'Below, trace the motion in three dimensions.'),
]


def score():
    marks = [0, 4, 15.5, 27, 42, 56]
    timeline = [dict(start_sec=a, end_sec=b) for a, b in zip(marks, marks[1:])]
    result = mix_narrated_soundtrack(timeline, CUES, OUT / 'v3.wav', rate=178)
    print(result, flush=True)
    if result['voice_lines'] != len(CUES):
        raise RuntimeError("Incomplete narration. Check macOS Daniel voice.")

# Source coordinates in the 1080p recordings. Preserve the aspect ratio of each view.
STUDIO = (14, 222, 1104, 566)
ARM = (196, 262, 750, 324)
LAB = (410, 150, 1090, 450)
SHOTS = [
    (1, 3.8, 4, ARM, 'Kinesis', 'Robotics workbench', 'SIMULATION'),
    (1, 0, 3.6, STUDIO, 'Pick up the red mug', 'Franka  /  Initial instruction', 'VOICE DEMO'),
    (1, 3.6, 3.5, STUDIO, 'Switch to the green bottle', 'Franka  /  Simulated interruption', 'VOICE DEMO'),
    (1, 3.9, 4.4, (568, 592, 546, 194), 'Bottle placement', 'Franka  /  Wrist camera', 'REPLAY'),
    (2, 0, 5, ARM, 'The target moves', 'A moving obstacle enters the scene', 'DISTURBANCE'),
    (2, 5, 6.5, STUDIO, 'Follow the gripper', 'External camera  +  Wrist camera', 'DISTURBANCE'),
    (3, 0, 3.6, (316, 262, 564, 244), 'DexHand', 'Five-finger gestures', 'EMBODIMENTS'),
    (3, 4, 3.5, (176, 226, 826, 360), 'Microduck', 'Desktop robot', 'EMBODIMENTS'),
    (3, 8.9, 7.9, ARM, 'Unitree Go2', 'Terrain switching', 'EMBODIMENTS'),
    (4, 0, 5.8, (0, 0, 1920, 1080), 'Choose a saved run', 'Benchmark lab', 'CACHED REPLAY'),
    (4, 5.8, 4.5, LAB, 'Two synchronized views', 'External camera  +  Wrist camera', 'CACHED REPLAY'),
    (4, 10.3, 3.7, (410, 604, 1090, 474), 'Inspect the trajectory', 'Kinesis  /  Benchmark lab', 'CACHED REPLAY'),
]


def ff(*args):
    subprocess.run([FF, '-hide_banner', '-loglevel', 'error', '-y', *map(str, args)], check=True)


def card(index, title, detail, label):
    base = Image.new('RGB', (1920, 1080), '#09131a')
    d = ImageDraw.Draw(base)
    mint = '#66f2c3'

    def write(x, y, text, size, color='white', font='Arial Bold', anchor='lm'):
        face = ImageFont.truetype('/System/Library/Fonts/Supplemental/' + font + '.ttf', size)
        d.text((x, y), text, font=face, fill=color, anchor=anchor)

    for i, height in enumerate((18, 36, 26)):
        x = 66 + 15*i
        d.rounded_rectangle((x, 52-height/2, x+8, 52+height/2), 4, fill=mint)
    write(126, 52, 'Kinesis', 38)
    write(1854, 52, f'{index+1:02}   /   {label}', 29, mint, 'Courier New Bold', 'rm')
    write(64, 970, title, 78 if index else 96)
    write(1854, 974, detail, 35, '#bdd0db', 'Arial', 'rm')
    d.line((64, 1044, 1856, 1044), fill='#28414a', width=5)
    path = OUT / f'v3_card_{index}.png'
    base.save(path)
    return path


def edit(index, shot, clips, crf):
    src, start, seconds, (x, y, w, h), title, detail, label = shot
    background = card(index, title, detail, label)
    dest = OUT / f'v3_cut_{index}.mp4'
    # A short eased lift on entry, with a continuous chapter progress line.
    # Stretch the final terrain sequence to match the narration.
    speed = max(1, seconds / (DURATIONS[src-1] - start))
    graph = (
        f'[0:v]setpts={speed}*PTS,fps=30,crop={w}:{h}:{x}:{y},scale=1792:780:force_original_aspect_ratio=decrease:'
        'force_divisible_by=2,setsar=1[view];'
        '[1:v]format=yuv420p[bg];'
        "[bg][view]overlay=(W-w)/2:'494-h/2+28*pow(max(0,1-t/0.45),3)'[composite];"
        'color=c=0x66f2c3:s=1792x6:r=30[bar];'
        f"[composite][bar]overlay=x='64-1792+1792*t/{seconds}':y=1042,"
        'drawbox=x=0:y=1042:w=64:h=6:color=0x09131a:t=fill,fade=in:d=0.16'
    )
    ff('-ss', start, '-i', clips[src-1], '-loop', 1, '-framerate', 30, '-i', background,
       '-filter_complex', graph, '-frames:v', round(seconds*30), '-c:v', 'libx264',
       '-preset', 'veryfast', '-crf', crf, '-pix_fmt', 'yuv420p', dest)
    print(dest.name, flush=True)
    return dest


def join(name, parts, audio=None):
    playlist = OUT / f'{name}.txt'
    playlist.write_text(''.join(f"file '{part.relative_to(OUT)}'\n" for part in parts))
    sound = []
    if audio:
        sound = ['-i', audio, '-i', ASSETS / 'kinesis_demo.zh.srt',
                 '-c:a', 'aac', '-b:a', '192k', '-c:s', 'mov_text',
                  '-metadata:s:s:0', 'language=zho', '-disposition:s:0', '0']
    ff('-f', 'concat', '-safe', 0, '-i', playlist, *sound, '-c:v', 'copy',
       '-movflags', '+faststart', OUT / name)
    (OUT / name).replace(ASSETS / name)


def publish(clips, cuts):
    # The redirect finishes before its capture buffer ends. Remove the idle tail.
    redirect = OUT / 'redirect_active.mp4'
    ff('-i', clips[0], '-frames:v', 255, '-c:v', 'libx264', '-preset', 'veryfast',
       '-crf', 16, '-pix_fmt', 'yuv420p', redirect)
    join('kinesis_workbench_demo.mp4', [redirect, *clips[1:]])
    join('kinesis_demo.mp4', cuts, OUT / 'v3.wav')
    movie = ASSETS / 'kinesis_demo.mp4'
    ff('-ss', 8.5, '-i', movie, '-frames:v', 1, ASSETS / 'kinesis_demo_poster.png')
    ff('-i', movie, '-filter_complex',
       "select='between(t,7.8,10)+between(t,31,33)+between(t,36,38)+between(t,48,50)',"
       "setpts=N/30/TB,fps=8,scale=720:-2,split[a][b];[a]palettegen=max_colors=160[p];"
       "[b][p]paletteuse=dither=bayer:bayer_scale=4", ASSETS / 'kinesis_demo_preview.gif')


def recordings():
    manifest = json.loads((CLIPS / 'workbench_manifest.json').read_text())
    if [item['duration_sec'] for item in manifest] != DURATIONS:
        raise ValueError('Refresh the workbench recordings before editing.')
    return [CLIPS / item['clip'] for item in manifest]


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--crf', type=int, default=18)
    parser.add_argument('--reuse-score', action='store_true',
                        help='Reuse the previous 56-second narration mix for fresh recordings')
    args = parser.parse_args()
    sources = recordings()
    if not args.reuse_score:
        score()
    publish(sources, [edit(i, shot, sources, args.crf) for i, shot in enumerate(SHOTS)])
