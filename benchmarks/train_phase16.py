"""Fit a bilinear region scorer and a two-class action head from demonstrations."""
from pathlib import Path
import sys
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rua.vla_policy import tokens, ALIASES, DIRECTIONS, visual, COLORS


def fit():
    examples = []
    for c,aliases in enumerate(ALIASES):
        for d,directions in enumerate(DIRECTIONS):
            for i,word in enumerate(aliases):
                for side in (directions[i],directions[i+2]):
                    for template in (("把{}色长条放在{}","{}的那块移到{}","将{}色物体送去{}")
                                     if i==0 else ("place {} in {}","move the {} bar to {}","put {} on {}")):
                        examples.append((tokens(template.format(word,side)),c,d))
    vocab = sorted(set(t for w,_,_ in examples for t in w))
    x,y,p,q = [],[],[],[]
    for words,c,d in examples:
        text = np.array([float(t in words) for t in vocab])
        p.append(text)
        q.append(np.eye(2)[d])
        for j,color in enumerate(COLORS):
            x.append(np.outer(text,visual(dict(color=color))).ravel())
            y.append(float(j==c))
    def ridge(a,b):
        a = np.array(a)
        return np.linalg.solve(a.T@a+.02*np.eye(a.shape[1]),a.T@b)
    return dict(samples=len(x),tokens=vocab,region=ridge(x,y).reshape(-1,4).round(8).tolist(),
                destination=ridge(p,q).round(8).tolist())


if __name__=="__main__":
    print(json.dumps(fit(),ensure_ascii=False,indent=2))
