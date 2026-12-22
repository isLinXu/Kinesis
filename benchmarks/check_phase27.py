"""Integrity and matched-protocol assertions, requiring only the standard library."""
import hashlib
import json
import math
from pathlib import Path
import sys


def check(out):
    def require(ok,reason):
        if not ok:
            raise ValueError(reason)

    def read(key):
        return json.loads((out/(key+".json")).read_text())

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    old = Path(__file__).resolve().parent/"results/phase26"
    hashes = read("sha256")
    for f in ("index.json","sensor.json","commands.json","adapters.json","mujoco.json",
              "rapier.json","push.pt","capture.json","synthetic.npz"):
        require(hashes[f]==digest(out/f),f)
    index = read("index")["episodes"]
    require(index[:33]==json.loads((old/"index.json").read_text())["episodes"],"changed training set")
    require([r["key"] for r in index[33:]]==[f"test-2-{i}" for i in range(4)]
            and all(r["cohort"]=="fresh" and r["split"]=="test" for r in index[33:]),"holdout")
    s = read("sensor")
    require(s["weights"]==digest(old/"rays.pt"),"sensor weights")
    for name in ("tum","static","gripper"):
        for split in (("test",) if name=="tum" else ("test","fresh")):
            r = s[name][split]
            require(0<r["kept"]<r["count"] and .87<=r["coverage"]<=.93 and
                    0<r["adapted"]<=min(r["baseline"],r["neural"])+.01,"sensor drift")
    a = read("adapters")
    require(a["base"]==digest(old/"decoder.pt"),"decoder weights")
    rows = read("commands")
    require([(r["name"],r["split"]) for r in rows]==[(n,"test") for n in a["adapters"]]+
            [("taco_play","fresh")] and rows[-1]["count"]==248,"action coverage")
    for r in rows:
        require(0<r["adapted"]<=min(r["constant"],r["network"])+.001,"negative transfer")
    for engine in ("mujoco","rapier"):
        result = read(engine)
        require(result["weights"]==hashes["push.pt"],"policy mismatch")
        rows = result["rows"]
        require([(r["disturbed"],r["mode"],r["seed"]) for r in rows]==
                [(d,m,i) for d in (False,True) for m in ("open","teacher","neural")
                 for i in range(271000,271048)],"unpaired trials")
        for i,r in enumerate(rows):
            require(r["initial"]==rows[(i//144)*144+i%48]["initial"],"changed initial state")
            require(math.isfinite(r["mm"]) and r["success"]==(r["mm"]<=30 and r["end"][3]<.01)
                    and 0<=r["attempts"]<=5,"invalid outcome")
        for start in (96,240):
            require(sum(r["success"] for r in rows[start:start+48])>=45,"closed loop")
    cap = read("capture")
    require(cap["source"]=="synthetic" and cap["matched"]==108 and cap["rejected"]==12
            and cap["max_age_ns"]<=20000000 and cap["max_skew_ns"]<=5000000,"capture")


if __name__=="__main__":
    check(Path(sys.argv[1]))
