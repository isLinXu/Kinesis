"""Check that a reproducible skill library clears independent simulation trials."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rua.task_graph import LIBRARY, compose, discover
from rua.episode import replay


def gate(library,batches,audits):
    compose(library)
    compose(library,True)
    seen = set(library["sources"])
    total = recovered = controls = 0
    for rows in batches:
        seeds = {r["seed"] for r in rows}
        if seen & seeds or len(seeds)!=6:
            raise ValueError("overlap or incomplete batch")
        seen.update(seeds)
        layout = set()
        for seed in seeds:
            group = [r for r in rows if r["seed"]==seed]
            conditions = {(r["fault"],r["replans"]) for r in group}
            if len(group)!=5 or conditions!={(None,2),("occlusion",2),("drop",2),
                                             ("double_drop",2),("double_drop",1)}:
                raise ValueError("missing control")
            side = group[0]["selection"]
            depth = 1+seed%3
            layout.add((side,depth))
            for r in group:
                if r["selection"]!=side or r["depth"]!=depth or not 0<r["steps"]<=1500:
                    raise ValueError("invalid trial")
                if r["replans"]==1:
                    if r["success"] or r["settled"] or r["reason"]!="retry_budget":
                        raise ValueError("invalid control")
                    controls += 1
                    continue
                if not r["success"] or not r["settled"] or r["completed"]!=depth or r["reason"]!="verified":
                    raise ValueError("unverified placement")
                if r["fault"]=="double_drop":
                    route = r["route"]
                    if len(route)!=depth+2 or route[-1] is not None or route[-2]==route[-3]:
                        raise ValueError("missing replan")
                    recovered += 1
                total += 1
        if layout!={(i,d) for i in range(2) for d in (1,2,3)}:
            raise ValueError("missing geometry")
    if not total or len(audits)!=5 or {r["fault"] for r in audits}!={None,"occlusion","double_drop","blind","neighbor"}:
        raise ValueError("missing audit")
    for r in audits:
        expected = r["fault"] not in ("neighbor","blind")
        if r["seed"] in seen or any(v!=expected for v in
                (r["success"],r["settled"],r["audit"]["verified"],r["audit"]["settled"])):
            raise ValueError("audit mismatch")
    return dict(simulation_only=True,verified=total,double_recovery=recovered,
                stopped_controls=controls,replays=len(audits),motion_authorized=False)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path,nargs="?",default=LIBRARY.parent)
    args = parser.parse_args()

    def load(path):
        return json.loads((args.directory/path).read_text())

    library = discover([json.loads((LIBRARY.parent.parent/"phase12/ui/visual.json").read_text())])
    if library!=json.loads(LIBRARY.read_text()) or library!=load("skills.json") or not replay(load("ui/visual.json"))["visual"]["verified"]:
        raise ValueError("artifact mismatch")
    print(json.dumps(gate(library,[load("paired.json"),load("holdout.json")],load("audit.json")),indent=2))
