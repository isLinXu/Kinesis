"""Small supervised language x visual-region policy for two bins in simulation."""
import json
import re
from pathlib import Path
import numpy as np

from .vla_geometry import COLORS

DATA = Path(__file__).resolve().parents[1]/"benchmarks/results/phase16"
DEFAULT = "麻烦把红色的那根挪到右边，谢谢"
BINS = [[-.26,-.14],[.26,-.14]]
ALIASES = (("红","red"),("蓝","blue"),("绿","green"),("黄","yellow"))
DIRECTIONS = (("左","left","a区","bin a"),("右","right","b区","bin b"))


def tokens(text):
    return re.findall(r"[a-z]+|[\u4e00-\u9fff]",text.lower())


def visual(row):
    # One-hot output of the RGB-D region detector, independent of its position.
    return np.array([float(c==row["color"]) for c in COLORS])


def choose(prompt,rows):
    if not isinstance(prompt,str) or not 1<=len(prompt)<=160 or len(rows)!=2:
        raise ValueError("需要两个可见物体和一条抓放指令")
    text = prompt.lower()
    # Resolve relative references against the measured frame, never catalogue IDs.
    for i,pattern in enumerate((r"左(?:手)?(?:边|侧)(?:的)?(?:那|这)?(?:一)?(?:根|块|个|长条)|\bleftmost\b",
                               r"右(?:手)?(?:边|侧)(?:的)?(?:那|这)?(?:一)?(?:根|块|个|长条)|\brightmost\b")):
        if re.search(pattern,text):
            order = sorted(rows,key=lambda r:r["xy"][0])
            if order[1]["xy"][0]-order[0]["xy"][0]<.04:
                raise ValueError("无法按位置区分物体")
            text = re.sub(pattern," "+order[i]["color"]+" ",text)
    words = set(tokens(text))
    if (re.search(r"不|别|停|取消|禁止|不要|除外|避免|还是|或者|如果|然后|再把|同时|除了|\b(no|not|never|stop|except|or|avoid|don't|if|then|without|never)\b",text)
            or not re.search(r"搬|拿|放|移|挪|送|抓|摆|运|收|归|\b(move|put|bring|take|place|send|transfer|carry|drop)\b",text)):
        raise ValueError("请指定单一肯定的搬运任务")
    names = [i for i,n in enumerate(ALIASES) if words.intersection(n)]
    dests = [i for i,n in enumerate(DIRECTIONS) if any(x in text for x in n)]
    if len(names)!=1 or len(dests)!=1:
        raise ValueError("请指定唯一颜色与落区")
    policy = json.loads((DATA/"weights.json").read_text())
    lang = np.array([int(t in words) for t in policy["tokens"]],float)
    match = lang@np.asarray(policy["region"])
    scores = np.stack([visual(r) for r in rows])@match
    bins = lang@np.asarray(policy["destination"])
    selected,site = int(scores.argmax()),int(bins.argmax())
    if (abs(scores[0]-scores[1])<.45 or abs(bins[0]-bins[1])<.45 or
            list(COLORS)[names[0]]!=rows[selected]["color"] or dests[0]!=site):
        raise ValueError("指令与可见物体不一致或动作置信度不足")
    return dict(index=selected,color=rows[selected]["color"],site=site,dest=BINS[site],
                scores=scores.round(4).tolist(),bin_scores=bins.round(4).tolist())
