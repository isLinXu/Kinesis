"""Score a read-only camera sequence. Scene truth is used only after inference."""
import argparse
import asyncio
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rua.config import RUAConfig
from rua.runtime import RUARuntime


async def check(ground):
    rt = RUARuntime(RUAConfig(), physics="mujoco")
    frames = []
    first = None
    for tick in range(12):
        # Change the block's color and pose without naming it to the detector.
        if tick == 1:
            rt.env.model.geom("blue_cube").rgba[:] = [.57,.34,.76,1.]
        if tick:
            rt.inject_disturbance("move_object",dict(obj_id="blue_cube",x=-.05-.009*tick,y=.17))
        rt.step_once()
        frame = await rt.scan_instances()
        rows = []
        remaining = set(rt.env.objects)
        for obj in frame["instances"]:
            if obj["surface_xyz"] is None:
                continue
            x,y,z = obj["surface_xyz"]
            if not remaining:
                break
            distances = [(math.dist((x,-y),rt.env.objects[oid].pos[:2]), oid) for oid in remaining]
            distance, oid = min(distances)
            if distance > .035:
                continue
            remaining.remove(oid)
            rows.append(dict(identity=oid,track=obj["track"],xy_mm=round(distance*1000,3)))
            if tick and oid=="blue_cube":
                first = first or obj["track"]
                if first != obj["track"]:
                    raise RuntimeError("Lost moving track")
        if not any(r["identity"]=="blue_cube" for r in rows):
            raise RuntimeError("Missing target")
        frames.append(dict(tick=tick,proposals=len(frame["instances"]),matches=rows,
                           unmatched=sorted(remaining)))
    report = dict(frames=frames,motion_authorized=False)
    if ground:
        # Use a new scene with original colors and a cold tracker.
        rt = RUARuntime(RUAConfig(), physics="mujoco")
        status = await asyncio.to_thread(rt.models.load_grounding_dino)
        if status["status"] != "ready":
            raise RuntimeError(status["error"])
        report["prompt"] = "blue square. red circle. yellow circle. green circle."
        report["snapshot"] = await rt.scan_instances(report["prompt"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--ground",action="store_true")
    args = parser.parse_args()
    result = asyncio.run(check(args.ground))
    with args.output.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print("Frames",len(result["frames"]),"matched",sum(len(r["matches"]) for r in result["frames"]))
