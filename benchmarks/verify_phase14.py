"""Validate disjoint evidence, transfer contracts, held-out trials and UI replay."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rua.skill_history import HISTORY, summarize, learn, choose
from rua.task_graph import LIBRARY, compose
from rua.episode import replay


def verify(train,history,skills,rows):
    if learn(summarize([]),train)!=history:
        raise ValueError("history mismatch")
    selected = choose(history)
    seeds = {r["seed"] for r in train}
    trained = {r["seed"] for r in train if r["skill"]==selected and r["success"]}
    if sorted(trained)!=skills["sources"] or compose(skills)!=compose(json.loads(LIBRARY.read_text())):
        raise ValueError("unverified transfer")
    test = {r["seed"] for r in rows}
    if seeds & test or len(test)<4:
        raise ValueError("invalid holdout")
    successes = shifts = stops = 0
    for seed in test:
        group = [r for r in rows if r["seed"]==seed]
        if len(group)!=4 or {r["fault"] for r in group}!={None,"occlusion","shift","blind"}:
            raise ValueError("missing trial")
        for r in group:
            expected = r["fault"]!="blind"
            if (r["skill"]!=selected or r["motion_authorized"] is not False or
                    r["goals"]!=group[0]["goals"] or r["selection"]!=group[0]["selection"] or
                    not 0<r["steps"]<=1800 or any(v is not expected for v in
                    (r["success"],r["settled"],r["audit"]["verified"],r["audit"]["settled"]))):
                raise ValueError("unverified trial")
            if not expected:
                if r["reason"]!="incomplete_view" or r["completed"]!=1:
                    raise ValueError("invalid blind stop")
                stops += 1
                continue
            shift = int(r["fault"]=="shift")
            if (r["reason"]!="verified" or r["replans"]!=shift or r["completed"]!=4+shift
                    or r["plan"][-1]["task"]!="verified"
                    or sum(bool(p.get("changed")) for p in r["plan"])!=shift
                    or any(p["actions"]!=compose(skills) for p in r["plan"][:-1])):
                raise ValueError("plan mismatch")
            successes += 1
            shifts += shift
    return dict(verified=successes,replanned=shifts,blind_stops=stops,
                skills=history["states"],simulation_only=True,motion_authorized=False)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path,nargs="?",default=HISTORY.parent)
    args = parser.parse_args()

    def load(path):
        return json.loads((args.directory/path).read_text())

    result = verify(load("train.json"),load("history.json"),load("skills.json"),load("holdout.json"))
    episode = load("ui/visual.json")
    if episode["physics_version"]!=9 or not replay(episode)["visual"]["verified"]:
        raise ValueError("missing v9 replay")
    result["ui_ticks"] = episode["ticks"]
    print(json.dumps(result,indent=2))
