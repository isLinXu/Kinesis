"""Additional stress cohort. Preserve every result, including failed attempts."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.run_phase23 import run


def cases():
    for seed in range(23000,23048):
        rng = np.random.default_rng(seed)
        poses = {name:rng.uniform([-12,-12,-180],[12,12,180]).tolist()
                 for name in ("red","blue","green")}
        text = ("Review the middle piece; relocate the leftmost object to the right bin"
                if seed%2 else "检视中间物件；将最左侧物件转运到右区")
        yield seed,text,"turn","transient" if seed%3==0 else "bars",poses,"verified"


if __name__=="__main__":
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(run,cases()))
    Path(sys.argv[1]).write_text(json.dumps(rows,indent=2,ensure_ascii=False,allow_nan=False))
