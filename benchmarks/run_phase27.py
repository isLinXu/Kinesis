"""Run in a fresh output directory, keeping the published evidence intact."""
from pathlib import Path
import json
import sys
import tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.demo_cache26 import digest
from benchmarks.holdout_phase27 import collect
from benchmarks.sensor_phase27 import evaluate as sensors
from benchmarks.decode_phase27 import evaluate as commands
from benchmarks.closed_phase27 import evaluate as closed
from benchmarks.capture_phase27 import evaluate as capture
from benchmarks.check_phase27 import check


def seal(out):
    manifest = {p.name:digest(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!="sha256.json"}
    (out/"sha256.json").write_text(json.dumps(manifest,indent=2))
    check(out)


def run(trajectories,shard,tum,out):
    out.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory() as folder:
        cache = Path(folder)
        for src in (trajectories/"phase26/cache").glob("*.npz"):
            if src.stem.startswith("test-2-"):
                raise ValueError("unexpected fresh episode in original cache")
            (cache/src.name).symlink_to(src.resolve())
        collect(shard,cache,out)
        sensors(tum,cache,out)
        commands(trajectories/"phase21",cache,out)
    closed(out)
    capture(out/"synthetic.npz")
    seal(out)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
