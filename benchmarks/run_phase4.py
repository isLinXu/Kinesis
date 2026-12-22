"""Local deterministic camera, goal invalidation and isolated rehearsal checks."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rua.config import RUAConfig
from rua.episode import replay
from rua.runtime import RUARuntime
from rua.table_vision import ANCHORS, TAGS, TableVision, detect
from rua.transfer import rehearse


PROGRAM = dict(goals=[
    dict(obj_id="red_mug", zone_id="coaster_b", after=["blue_cube"]),
    dict(obj_id="blue_cube", zone_id="tray_a", inspect=True),
])
XY = {10: (-.08, .14), 11: (-.23, .09), 12: (.1, .16), 13: (-.16, -.09), 14: (.04, -.06)}


def fixture(points=None, skip=(), shift=0, duplicate=False):
    """Generate raw pixels only. The detector receives no marker coordinates."""
    image = np.full((760, 1120), 245, np.uint8)
    tags = {**dict(enumerate(ANCHORS)), **(XY if points is None else points)}
    tags[4] = (shift, 0)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    def draw(tag, x, y):
        i, j = round(380-y*1000), round(560+x*1000)
        image[i-24:i+24,j-24:j+24] = cv2.aruco.generateImageMarker(dictionary, tag, 48)
    for tag, point in tags.items():
        if tag not in skip:
            draw(tag, *point)
    if duplicate:
        draw(10, .2, .1)
    src = np.float32([[0, 0], [1119, 0], [1119, 759], [0, 759]])
    dst = np.float32([[66, 21], [1043, 4], [1118, 742], [4, 757]])
    image = cv2.warpPerspective(image, cv2.getPerspectiveTransform(src, dst), (1120, 760), borderValue=245)
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 78])[1].tobytes()


def run():
    camera = TableVision(True)
    for i in range(3):
        raw = fixture()
        camera.accept(detect(raw, ANCHORS), i*.05, "synthetic_jpeg", None, now=i*.05)
    table = camera.snapshot(.11)
    errors = {k: round(float(np.linalg.norm(np.array(table["objects"][k])-XY[tag])*1000), 3)
              for tag, k in TAGS.items()}
    if max(errors.values()) > 2:
        raise RuntimeError(errors)
    rt = RUARuntime(RUAConfig())
    rehearsal = rehearse(table, PROGRAM, rt.hardware.safety)
    if rehearsal["mission"]["status"] != "succeeded":
        raise RuntimeError(rehearsal["mission"])
    rt.mission.start(rt, PROGRAM)
    moved = False
    for _ in range(1500):
        rt.step_once()
        if not moved and "blue_cube" in rt.mission.satisfied and rt.agent.active_task:
            rt.inject_disturbance("move_object", dict(obj_id="blue_cube", x=-.08, y=.14))
            moved = True
        if rt.mission.status != "running":
            break
    data = rt.episode.export()
    audit = replay(data)
    if not moved or rt.mission.replans != 1 or rt.mission.status != "succeeded":
        raise RuntimeError(rt.mission.snapshot())
    return dict(input="synthetic_jpeg", error_mm=errors, isolated=rehearsal["audit"],
                recovery=rt.mission.snapshot(), ticks=data["ticks"],
                events=[e for e in data["events"] if e["kind"] == "mission"], skill_metrics=audit["metrics"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    result = run()
    if args.save:
        with args.save.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
    print(result["error_mm"], result["recovery"]["status"], result["ticks"])
