"""Dependency-free release check over frozen evidence. No training data required."""
import hashlib
import json
from pathlib import Path
import sys


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(value,message):
    if not value:
        raise ValueError(message)


def check(out):
    def read(name):
        return json.loads((out/(name+".json")).read_text())
    plan = Path(__file__).with_name("design24.json")
    spec = json.loads(plan.read_text())
    models,ops,geom = map(read,("models","operations","geometry"))
    for block in (models,ops,geom):
        require(block["design"]==digest(plan),"protocol changed")
    require(ops["surface"]==geom["surface"]==digest(out/"surface.npz"),"surface model changed")
    require(models["cache"]==digest(out/"cameras.json"),"camera provenance changed")
    sources = list(models["domains"])
    expected = {f"{i}-{s}-{arm}.npz" for i in range(len(sources))
                for arm in spec["arms"] for s in spec["seeds"]}
    require(len(sources)==4 and set(models["weights"])==expected,"missing intervention")
    require(sorted(r["file"] for r in models["runs"])==sorted(expected),"duplicate training run")
    for key,value in models["weights"].items():
        require(digest(out/key)==value,"checkpoint changed")
    evaluation,fusion,appearance = map(read,("evaluation","fusion","appearance"))
    require(evaluation["models"]==fusion["models"]==digest(out/"models.json"),"stale evaluation")
    require(appearance["fusion"]==digest(out/"fusion.json"),"stale grouping")
    require(fusion["prior"]==digest(out.parent/"phase23"/"policy.json"),"prior changed")
    for i,name in enumerate(sources):
        group = [r for r in models["runs"] if r["source"]==name]
        chosen = min(("target","donor"),key=lambda a:sum(r["validation"] for r in group if r["arm"]==a))
        require(models["domains"][name]["selected"]==[f"{i}-{s}-{chosen}.npz" for s in spec["seeds"]],
                "invalid routing")
        row = fusion["domains"][name]["validation"]
        require(all(row["fused"][k]<=row["prior"][k]+1e-6 for k in ("mm","degrees","action")),
                "validation regression")
        episodes = [r for r in appearance["episodes"] if r["name"]==name]
        require(len(set(r["episode"] for r in episodes))==len(episodes)==evaluation["domains"][name]["episodes"],
                "missing episode")
        require(sum(r["prior"]["frames"] for r in episodes)==row_count(fusion,name),"missing frames")
    for key,record in (("operations",ops),("geometry",geom)):
        require([r["seed"] for r in record["rows"]]==list(range(*spec[key])),"incomplete "+key)
    for i,r in enumerate(ops["rows"]):
        mode = spec["faults"][(i+i//8)%8]
        expect = dict(opaque="insufficient_views",jam="retry_exhausted",blind="vision_lost").get(mode,"verified")
        require(r["case"]==mode and r["reason"]==expect and r["passed"] and
                r["review"]["verified"]==r["success"]==(expect=="verified"),"unexpected trial outcome")
    require(ops["completed"]==sum(r["success"] for r in ops["rows"]),"invalid success count")
    items = [o for r in geom["rows"] for o in r["objects"]]
    require(len(items)==geom["measured"]==3*len(geom["rows"]),"geometry coverage")
    require(geom["accepted"]==sum(o["accepted"] for o in items),"geometry acceptance")
    return dict(weights=len(expected),episodes=len(appearance["episodes"]),objects=len(items),
                scenarios=len(ops["rows"]),successes=ops["completed"])


def row_count(fusion,name):
    return fusion["domains"][name]["test"]["fused"]["frames"]


if __name__=="__main__":
    print(json.dumps(check(Path(sys.argv[1]))))
