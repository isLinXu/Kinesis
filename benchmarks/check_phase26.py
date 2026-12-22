"""Offline integrity and protocol checks. Passing does not certify hardware."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import sys


def check(out):
    def require(ok,key):
        if not ok:
            raise ValueError(key)

    def read(key):
        return json.loads((out/(key+".json")).read_text())

    manifest = read("sha256")
    for name in ("index.json","actions.json","panda.json","fetch.json","depth.json","xyz.json",
                 "rapier.json","decoder.pt","rays.pt","ui/visual.json","ui/pick.png","ui/review.png","ui/mobile.png"):
        require(hashlib.sha256((out/name).read_bytes()).hexdigest()==manifest[name],name)
    idx = read("index")
    rows = idx["episodes"]
    require(len(idx["sha256"])==6 and len(set(r["key"] for r in rows))==33,"episode count")
    require(Counter(r["split"] for r in rows)==dict(train=15,cal=4,test=14),"split")
    require(all(r["keep"] and not r["overlaps"] and r["steps"]==65 and r["raw"]==66 for r in rows),"boundaries")
    actions = read("actions")
    names = ["droid_100","utokyo_xarm_pick_and_place","austin_buds_dataset","taco_play"]
    require([(r["seed"],r["depth"],r["name"]) for r in actions]==
            [(s,b,n) for s in range(2601,2604) for b in (False,True) for n in names],"paired training")
    require(all(r["test"]>0 and 0<r["mm"]<r["stationary_mm"] for r in actions),"motion")
    for view in ("static","gripper"):
        a = read("depth")[view]
        require(0<a["kept"]<a["samples"] and 0<a["coverage"]<=1 and a["q"]>0,"calibration")
    xyz = read("xyz")
    require(xyz["desk"]["source"]!=xyz["plant"]["source"] and xyz["plant"]["samples"]>100000,"external")
    p = read("panda")
    require([r["seed"] for r in p]==list(range(262000,262064)),"Panda seeds")
    require(Counter(r["fault"] for r in p)==dict.fromkeys("turn combo reacquire miss slip blind jam opaque".split(),8),"faults")
    stops = dict(opaque="insufficient_views",blind="vision_lost",jam="retry_exhausted")
    for r in p:
        require(r["passed"] and r["reason"]==stops.get(r["fault"],"verified")
                and r["success"]==r["review"]["verified"]==(r["fault"] not in stops),"operation")
    f = read("fetch")
    require([(r["seed"],r["mode"]) for r in f]==[(i,m) for i in range(263000,263064)
            for m in ("clean","monitor","miss","recover")],"Fetch pairs")
    require(all(r["fault"]==(r["mode"] in ("miss","recover")) and
                r["success"]==(r["steps"]==50 and r["stable_steps"]>=5) for r in f),"Fetch oracle")
    rapier = read("rapier")
    require(rapier["engine"]=="0.17.3","engine")
    trials = rapier["rows"]
    require([(r["seed"],r["disturbed"],r["feedback"]) for r in trials]==
            [(i,d,b) for i in range(264000,264128) for d in (False,True) for b in (False,True)],"Rapier pairs")
    require(all(a["displaced"]==b["displaced"] for a,b in zip(trials[::2],trials[1::2])),"initial states")
    require(read("ui/visual")["physics_version"]==21,"UI")


if __name__=="__main__":
    check(Path(sys.argv[1]))
