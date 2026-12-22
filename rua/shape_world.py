"""Seed-stable tabletop curriculum. All dimensions in millimetres before scaling."""
import numpy as np
from .visual_scene import CompoundPanda


def footprint(rng, novel):
    width = int(rng.integers(38, 46))
    parts = [(0, 0, width, 60)]
    for sign in (-1, 1):
        w = int(rng.integers(46, 81))
        dx = int(rng.integers(-9, 10))
        if novel:
            # Split prongs and recessed edges are absent from training.
            for side in (-1, 1):
                parts.append((dx + side*w*.27, sign*40, w*.46, 20))
        else:
            h = int(rng.integers(11, 21))
            parts.append((dx, sign*(30+h/2), w, h))
    return (np.array(parts)*.001).tolist()


class ShapeWorld(CompoundPanda):
    PHYSICS_VERSION = physics_version = 15

    def __init__(self,seed,masks=None):
        from .multitask import COLORS
        self.masks = {} if masks is None else masks
        if not isinstance(self.masks,dict) or set(self.masks)-set(COLORS[:3]):
            raise ValueError("unknown object color")
        self.custom = {(COLORS.index(k)-seed)%3:decompose(v) for k,v in self.masks.items()}
        super().__init__(seed)

    def populate(self):
        super().populate()
        rng = np.random.default_rng(self.seed+1000000)
        novel = self.seed % 10000 >= 9000
        for i,obj in enumerate(self.objects.values()):
            obj.family = "split" if novel else "solid"
            obj.pieces = footprint(rng, novel)
            if i in self.custom:
                obj.family = "custom"
                obj.pieces = self.custom[i]
            obj.pos[0] += float(rng.uniform(-.018, .018))
            obj.yaw = float(rng.uniform(-.94, .94))


def decompose(rows):
    """Connected binary silhouette, 10 mm per cell. Preserve holes and concavities."""
    if (not isinstance(rows,list) or not 3<=len(rows)<=10
            or any(not isinstance(r,str) or not 3<=len(r)<=10 or
                   len(r)!=len(rows[0]) or set(r)-set("01") for r in rows)):
        raise ValueError("expected a rectangular binary silhouette")
    cells = {(x,y) for y,row in enumerate(rows) for x,c in enumerate(row) if c=="1"}
    if len(cells)<12:
        raise ValueError("insufficient footprint")
    pending = {next(iter(cells))}
    seen = set()
    while pending:
        x,y = pending.pop()
        seen.add((x,y))
        pending |= ({(x+1,y),(x-1,y),(x,y+1),(x,y-1)} & cells)-seen
    if cells!=seen:
        raise ValueError("disconnected silhouette")
    center = np.mean(sorted(cells),axis=0)
    pieces = []
    while cells:
        x,y = min(cells,key=lambda p:(p[1],p[0]))
        w,h = 1,1
        while (x+w,y) in cells:
            w += 1
        while all((u,y+h) in cells for u in range(x,x+w)):
            h += 1
        cells.difference_update((u,v) for u in range(x,x+w) for v in range(y,y+h))
        pieces.append([float((x+(w-1)/2-center[0])*.01),
                       float((center[1]-y-(h-1)/2)*.01),w*.01,h*.01])
    if len(pieces)>16:
        raise ValueError("too many collision components")
    return pieces
