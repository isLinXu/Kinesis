"""Fit a local profile from separate fit/ and test/ folders. Never open a camera implicitly."""
import argparse
import json
from pathlib import Path
import sys

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rua.calibration import fit


def images(folder):
    for name in ("fit", "test"):
        for path in sorted((folder/name).iterdir()):
            if path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                yield cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), name == "test"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--device", required=True, help="e.g. opencv:0 or realsense:<serial>")
    parser.add_argument("--rig", type=Path, help="JSON with measured anchors, heights and tool_offset")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    profile = fit(images(args.folder), args.device)
    payload = profile
    if args.rig:
        from rua.table_vision import TableVision
        rig = json.loads(args.rig.read_text())
        if not isinstance(rig, dict) or set(rig) != {"anchors", "heights", "tool_offset"} or not rig["heights"] or rig["tool_offset"] is None:
            parser.error("Expected anchors, heights and tool_offset")
        payload = dict(rig, enabled=True, profile=profile)
        TableVision.configure(payload)
    with args.output.open("x") as out:
        json.dump(payload, out, allow_nan=False, indent=2)
    print(json.dumps(profile["quality"], indent=2))
