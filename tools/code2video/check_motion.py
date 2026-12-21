"""Measure visible updates in the arm and wrist views of the full UI recording."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def measure(video, lengths=(255, 345)):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened() or cap.get(cv2.CAP_PROP_FPS) != 30:
        raise ValueError(f"Expected a 30 fps workbench recording: {video}")
    for name, length in zip(('redirect', 'obstacle'), lengths):
        prev = None
        updates = [0]
        for i in range(length):
            ok, frame = cap.read()
            if not ok or frame.shape[:2] != (1080, 1920):
                raise ValueError(f"Missing or invalid frame {i} in {name}")
            # Ignore telemetry, buttons, chart animation, labels and timestamps.
            gray = cv2.cvtColor(frame[264:776, 300:1100], cv2.COLOR_BGR2GRAY)
            gray[320:380] = 0
            gray[380:, :286] = 0
            if prev is not None:
                diff = cv2.absdiff(gray, prev)
                if cv2.countNonZero(cv2.threshold(diff, 18, 255, cv2.THRESH_BINARY)[1]) >= 120:
                    updates.append(i)
            prev = gray
        gaps = np.diff(updates + [length])
        yield dict(scene=name, visible_frames=len(updates), total_frames=length,
                   longest_hold_ms=round(gaps.max().item()*1000/30),
                   p95_hold_ms=round(np.percentile(gaps, 95)/30*1000))
    cap.release()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('--untrimmed', action='store_true', help='Check the original 52-second cut')
    args = parser.parse_args()
    print(json.dumps(list(measure(args.video, (345, 345) if args.untrimmed else (255, 345))), indent=2))
