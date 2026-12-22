"""Run the local foundation model once per scene. Store bounded decision evidence."""
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rua.visual_scene import FoundationPanda
from rua.reconstruction import scan
from rua.foundation import score

PROMPTS = ["请把红色那块放到右边","Please take the green block to the left bin",
           "帮我把绿色那根送去右手边","Send the red piece to bin A"]


TRANSFER = ["请把蓝色积木放到右侧","Move the blue bar to the left bin",
            "Place the yellow piece in the right bin","把黄色那根送去左边"]


def collect(start,prompts=PROMPTS):
    records = []
    for i,t in enumerate(prompts):
        env = FoundationPanda(start+i)
        rows = scan(env)
        scores = score(env.rgbd()[0],t,rows)
        item = dict(seed=start+i,prompt=t,colors=[r["color"] for r in rows],scores=scores)
        print(item,flush=True)
        records.append(item)
    return records


if __name__=="__main__":
    data = collect(int(sys.argv[2]) if len(sys.argv)>2 else 170000,
                   TRANSFER if "--transfer" in sys.argv else PROMPTS)
    with open(sys.argv[1],"x") as out:
        json.dump(data,out,ensure_ascii=False,indent=2)
