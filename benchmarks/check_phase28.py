"""Offline evidence checks. No hardware authorization."""
import sys
import json
import hashlib
from pathlib import Path


def check(out):
    def require(ok,label):
        if not ok:
            raise ValueError(label)

    def read(key):
        return json.loads((out/(key+".json")).read_text())

    hashes = read("sha256")
    for file in ("servo.pt","guard.pt","transfer.pt","transfer.json","tail.json","sample.npz",
                 "acceptance.json","example.json","mujoco.json","rapier.json"):
        require(hashes[file]==hashlib.sha256((out/file).read_bytes()).hexdigest(),file)
    for name in ("mujoco","rapier"):
        result = read(name)
        require(result["weights"]==hashes["servo.pt"],"policy mismatch")
        rows = result["rows"]
        require([(r["split"],r["mode"],r["seed"]) for r in rows]==
                [(split,m,i) for split,seeds in (("development",range(281000,281024)),("held_out",range(282000,282032)))
                 for m in ("clean","stale","feedback","miss","raster") for i in seeds],"coverage")
        initial = {}
        for r in rows:
            key = r["seed"],r["mode"] in ("stale","feedback","raster")
            gap = max(abs(x-y) for x,y in zip(initial.setdefault(key,r["shift"]),r["shift"]))
            require(gap<=1e-5,"unmatched disturbance")
            require(r["success"]==(r["minimum"]>.105 and r["end"][7]<.03),"lift criterion")
            if r["mode"]=="miss":
                require(r["attempts"]==2 and r["lifts"][0]<.065,"recovery")
        for m in ("clean","feedback","miss"):
            require(sum(r["success"] for r in rows if r["mode"]==m and r["split"]=="held_out")>=28,"held-out lift")
    transfer = read("transfer")
    require(len(transfer)==4,"embodiments")
    for name,item in transfer.items():
        require(set(item["donors"])==set(transfer)-{name},"target leakage")
        require(len(set(item["support"]))==10 and not set(item["test_ids"])&set(item["support"]),"overlap")
        require(set(item["routed"])=={"0","1","5","10"} and item["routed"]["0"]["choice"]==0,"shots")
    for view in ("tum","static","gripper"):
        for part in (("test",) if view=="tum" else ("test","fresh")):
            a = read("tail")[view][part]
            require(a["guard"]["n"]==a["width"]["n"] and .4<a["guard"]["n"]/a["all"]["n"]<.95,"budget")
            require(0<a["guard"]["p95"]<a["all"]["p95"],"tail")
    reviews = read("acceptance")
    require([reviews[k]["quality_passed"] for k in ("normal","strict","range")]==[True,False,False],"review")
    require(all(r["source"]=="synthetic" and r["sha256"]==hashes["sample.npz"] and
                not r["motion_authorized"] and r["requires_site_review"] for r in reviews.values()),"authorization")


if __name__=="__main__":
    check(Path(sys.argv[1]))
