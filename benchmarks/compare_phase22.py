"""Pair measurements by seed, retaining the sign of each transfer effect."""
from pathlib import Path
import sys
import json
from statistics import mean


def paired(rows,score):
    pairs = {}
    for r in rows:
        values = pairs.setdefault(r["seed"],{})
        if r["transfer"] in values:
            raise ValueError("duplicate experiment")
        values[r["transfer"]] = score(r)
    if not pairs or any(set(pair)!={True,False} for pair in pairs.values()):
        raise ValueError("unpaired runs")
    deltas = [p[True]-p[False] for p in pairs.values()]
    return dict(transfer=mean(p[True] for p in pairs.values()),
                control=mean(p[False] for p in pairs.values()),delta=mean(deltas),
                improved=sum(d<0 for d in deltas),pairs=len(pairs))


def compare(root):
    fit = json.loads((root/"fit.json").read_text())
    adapt = json.loads((root/"adapt.json").read_text())
    runs = fit["runs"]
    if any(r["selected"]!=r["validation"].index(min(r["validation"]))+1 for r in runs):
        raise ValueError("checkpoint selection mismatch")
    results = dict(validation_chunk=paired(runs,lambda r:min(r["validation"])),
                   held_out=paired(runs,lambda r:r["test"]["action"]),
                   novel=paired(runs,lambda r:r["novel"]["action"]),
                   adaptation=paired(adapt["runs"],lambda r:r["action"]),
                   domains={k:paired(runs,lambda r:r["domains"][k]["action"])
                            for k in runs[0]["domains"]})
    (root/"comparison.json").write_text(json.dumps(results,indent=2))


if __name__=="__main__":
    compare(Path(sys.argv[1]))
