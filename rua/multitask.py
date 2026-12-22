"""Language-conditioned imitation for all ten phases. No simulation dependencies."""
import json
from pathlib import Path
import re
import numpy as np
from .vla_policy import ALIASES, tokens
from .offline_policy import STAGES

DATA = Path(__file__).resolve().parents[1]/"benchmarks/results/phase18"
TASKS = ("left","right","near_left","near_right","inspect")
SITES = [[-.26,-.14],[.26,-.14],[-.315,-.18],[.315,-.18]]
COLORS = [a[1] for a in ALIASES]
WORDS = ("left","right","左","右","near","近","inspect","检查")


def parse(text):
    if not isinstance(text,str) or not 1<=len(text)<=160:
        raise ValueError("invalid instruction")
    w = set(tokens(text))
    names = [i for i,a in enumerate(ALIASES) if w.intersection(a)]
    bits = np.array([float(k in w) for k in WORDS])
    # Chinese tokenizer splits characters.
    bits[-1] = float("检查" in text)
    sides = bits[:4].sum()
    inspect = bits[-2:].sum()
    if (len(names)!=1 or sides+inspect!=1 or (inspect and bits[4:6].sum())
            or re.search(r"不|别|取消|停|禁止|或|再|然后|同时|如果|除|避免|\b(no|never|not|stop|if|don't|or|then|except|avoid|without)\b",text.lower())
            or not (inspect or re.search(r"放|移|搬|送|挪|\b(move|put|bring|place|send|take)\b",text.lower()))):
        raise ValueError("请指定唯一物体和左、右、左近、右近落区，或检查一个物体")
    return names[0],np.r_[bits,bits[:4]*bits[4:6].sum()]


def prompt(color,task,english):
    if english:
        return ("Inspect the "+COLORS[color]+" block" if task==4 else
                "Move the "+COLORS[color]+" piece to the "+TASKS[task].replace("_"," ")+" bin")
    return ("检查"+ALIASES[color][0]+"色物体" if task==4 else
            "请把"+ALIASES[color][0]+"色物体放到"+["左","右","左近","右近"][task]+"区")


def decode(model,text,rows):
    name,bits = parse(text)
    probs = bits@np.asarray(model["language"])
    task = int(probs.argmax())
    scores = np.asarray(model["match"])[name,[COLORS.index(r["color"]) for r in rows]]
    if (len(rows)<2 or scores.max()<.8 or np.sum(scores>.5)!=1 or
            probs.max()-np.sort(probs)[-2]<.4):
        raise ValueError("ambiguous scene or task")
    idx = int(scores.argmax())
    if rows[idx]["color"]!=COLORS[name]:
        raise ValueError("color mismatch")
    return dict(index=idx,color=COLORS[name],task=TASKS[task],
                dest=rows[idx]["xy"] if task==4 else SITES[task])


def context(tcp,raised):
    return np.array([1.,*tcp,float(raised)])


def policy(model,action,pose,stage,raised,pos):
    key = TASKS.index(action["task"])
    i = STAGES.index(stage)
    goal = context(pose["tcp"],raised)@np.asarray(model["goals"][key][i])
    delta = goal-pos
    d = np.linalg.norm(delta)
    limit = .014 if stage in ("lift","carry","place") else .017
    speed = min(limit,max(0.,d*model["gain"][i]))
    cmd = delta*(speed/max(d,1e-10))
    return goal,cmd,model["grip"][i]
