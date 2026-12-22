"""Persistent, conservative association of anonymous tabletop observations."""
import math


class TableTracks:
    def __init__(self, rows, selected):
        self.templates = rows
        self.last = rows[:]
        self.selected = selected
        self.seen = [0]*len(rows)
        self.visible = set(range(len(rows)))
        self.suspect = set()
        self.recovered = 0
        self.explorations = []

    def update(self, tick, rows, attached=None):
        # Reserve only unambiguous associations. A carried object can disappear
        # behind the fingers and reappear far from its original position.
        edges = []
        for i, template in enumerate(self.templates):
            center = attached if attached is not None and i==self.selected else self.last[i]["xy"]
            edges.append([j for j,r in enumerate(rows)
                          if math.dist(template["rgb"],r["rgb"]) < 42
                          and r["support"]>=.78*template["support"]
                          and all(a>=b-1 for a,b in zip(r["bbox"][2:],template["bbox"][2:]))
                          and abs(template["height"]-r["height"]) < .007
                          and math.dist(center,r["xy"]) < .055])
        visible = set()
        for i, candidates in enumerate(edges):
            if len(candidates)!=1 or sum(candidates[0] in e for e in edges)!=1:
                continue
            visible.add(i)
            if i not in self.visible:
                self.recovered += 1
            self.seen[i] = tick
            self.last[i] = rows[candidates[0]]
        self.visible = visible
        return self.snapshot(tick)

    def snapshot(self,tick):
        return [dict(id=i,age=tick-self.seen[i],xy=r["xy"]) for i,r in enumerate(self.last)]

    def neighbors(self):
        return [r for i,r in enumerate(self.last) if i!=self.selected]

    def explore(self, tick, tcp):
        # Move the occluding hand away from uncertain image regions. Approximate
        # its optical footprint by the projected TCP at the standoff height.
        candidates = [[x,-.125,.245] for x in (-.14,0.,.14)]
        def utility(p):
            shadow = [v/(1-p[2]) for v in p[:2]]
            return sum((2 if i==self.selected else 1)*(1+min(3,(tick-self.seen[i])/8))
                       *min(.4,math.dist(shadow,r["xy"])) for i,r in enumerate(self.last)
                       ) - .6*math.dist(tcp,p)
        scores = list(map(utility,candidates))
        choice = scores.index(max(scores))
        self.explorations.append(dict(tick=tick,utilities=scores,choice=choice))
        return candidates[choice]
