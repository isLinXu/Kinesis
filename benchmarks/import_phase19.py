"""Offline-only ingestion. External provenance is declared, never inferred from pixels."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rua.interaction_data import validate

SOURCE = "physical_declared"


def align(raw):
    if raw["source"].item()!=SOURCE or not all(str(raw[key].item()).strip()
            for key in ("robot_id","camera_id","calibration_id","session")):
        raise ValueError("external provenance required")
    a = dict(raw)
    times,frames = a["time"],a["frame_time"]
    if times.ndim!=1 or frames.ndim!=1 or np.any(np.diff(frames)<=0):
        raise ValueError("invalid timestamps")
    # Keep only the most recent frame available at each action timestamp.
    idx = np.searchsorted(frames,times,side="right")-1
    if np.any(idx<0) or np.any(times-frames[idx]>.08):
        raise ValueError("missing recent frame")
    used,a["frame"] = np.unique(idx,return_inverse=True)
    for key in ("rgb","depth","frame_time"):
        if len(a[key])!=len(frames):
            raise ValueError("unpaired camera data")
        a[key] = a[key][used]
    if not np.allclose(np.diff(times),.04,atol=.01,rtol=0):
        raise ValueError("requires 25 Hz command stream")
    if not np.allclose(a["after"][:-1],a["state"][1:,:3],atol=.002,rtol=0):
        raise ValueError("discontinuous TCP feedback")
    return validate(a,SOURCE)


def ingest(spec,out):
    rows,seen = [],set()
    inputs = json.loads(spec.read_text())
    if not inputs:
        raise ValueError("empty import")
    for entry in inputs:
        split = entry["split"]
        with np.load(spec.parent/entry["file"],allow_pickle=False) as f:
            a = align(dict(f))
        ident = str(a["session"].item())
        if ident in seen or split not in ("train","validation","test"):
            raise ValueError("duplicate session or unknown split")
        seen.add(ident)
        rows.append((a,dict(file=f"record-{len(rows)}.npz",session=ident,split=split,
            success=bool(a["success"]),steps=len(a["time"]),frames=len(a["frame_time"]))))
    out.mkdir(exist_ok=False,parents=True)
    for a,row in rows:
        np.savez_compressed(out/row["file"],**a)
    (out/"manifest.json").write_text(json.dumps(dict(source=SOURCE,episodes=[r for _,r in rows]),indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    ingest(args.manifest,args.output)
