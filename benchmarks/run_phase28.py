"""Rebuild the phase 28 experiments in an empty directory."""
import sys
import json
import tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.demo_cache26 import digest
from benchmarks.tail_phase28 import evaluate as risk
from benchmarks.transfer_phase28 import evaluate as transfer
from benchmarks.grasp_phase28 import evaluate as grasp
from benchmarks.accept_phase28 import evaluate as review


def seal(out):
    files = {p.name:digest(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!="sha256.json"}
    (out/"sha256.json").write_text(json.dumps(files,indent=2))
    from benchmarks.check_phase28 import check
    check(out)


def run(data,tum,out):
    out.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory() as folder:
        cache = Path(folder)
        for phase in ("phase26","phase27"):
            for p in (data/phase/"cache").glob("*.npz"):
                (cache/p.name).symlink_to(p.resolve())
        risk(tum,cache,out)
    transfer(data/"phase21",out)
    grasp(out)
    review(out)
    seal(out)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
