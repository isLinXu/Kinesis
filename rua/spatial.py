"""Ground a set of relational goals in distinct tabletop sites."""
from collections import deque
from itertools import permutations
import math

from .stack_task import near, same, unique
from .visual_pick import Blocked

KEYS = ("L0","L1","R0","R1")
SITES = [[-.26,-.14],[-.135,-.055],[.135,-.055],[.26,-.14]]
SPARE = [-.31,.05]


def holds(a,relation,b):
    dx,dy = a[0]-b[0],a[1]-b[1]
    return {"left":dx<-.05,"right":dx>.05,"front":dy<-.05,"behind":dy>.05,
            "near":math.hypot(dx,dy)<.2,"far":math.hypot(dx,dy)>.3}.get(relation,False)


def assign(goals,positions):
    if not isinstance(goals,list) or not 1<=len(goals)<=24:
        raise ValueError("invalid spatial goals")
    for g in goals:
        if (not isinstance(g,list) or len(g)!=3 or g[0] not in KEYS or g[2] not in KEYS
                or g[0]==g[2] or g[1] not in ("left","right","front","behind","near","far")):
            raise ValueError("invalid predicate")
    feasible = []
    for order in permutations(range(len(SITES))):
        layout = dict(zip(KEYS,order))
        if all(holds(SITES[layout[a]],rel,SITES[layout[b]]) for a,rel,b in goals):
            cost = sum(math.dist(positions[k],SITES[i]) for k,i in layout.items())
            feasible.append((cost,order))
    if not feasible:
        raise ValueError("conflicting spatial goals")
    return dict(zip(KEYS,min(feasible)[1]))


def default_goals(side):
    first,second = ("L","R") if not side else ("R","L")
    return [[first+"0","left",second+"0"],[first+"1","near",first+"0"],
            [second+"1","near",second+"0"],["L0","front","L1"],["R0","front","R1"]]


def route(objects,layout):
    """Breadth-first placement search. Allow a temporary site to break cycles."""
    sites = SITES+[SPARE]
    initial = tuple(next((i for i,p in enumerate(sites) if near(objects[k],p,.025)),-1)
                    if k in objects else -2 for k in KEYS)
    goal = tuple(layout[k] for k in KEYS)
    queue = deque([(initial,[])])
    seen = {initial}
    while queue:
        state,path = queue.popleft()
        if state==goal:
            return path
        for j,k in enumerate(KEYS):
            if state[j] in (-2,goal[j]):
                continue
            for site in (goal[j],len(SITES)):
                if site in state or any((p==-1 and n in objects and near(objects[n],sites[site],.085))
                                        for n,p in zip(KEYS,state)):
                    continue
                nxt = list(state)
                nxt[j] = site
                if j%2 and nxt[j-1]==-2:
                    nxt[j-1] = -1
                if tuple(nxt) not in seen:
                    seen.add(tuple(nxt))
                    queue.append((tuple(nxt),path+[[k,site]]))
    raise Blocked("no_route")


def overlap(top,base):
    # Axis-aligned projection of the known 50 mm and 58 mm cube footprints.
    widths = [max(0.,min(.05,.054-abs(a-b))) for a,b in zip(top,base)]
    return round(math.prod(widths)/.05**2,4)


def observe(previous,rows,moved,skill):
    """Associate visible colors first. Bind each new base by physical support."""
    current = {}
    for name,old in previous.items():
        obj = unique(rows,old)
        if obj["level"]!=(1 if name==moved else old["level"]):
            raise Blocked("level_changed")
        current[name] = obj
    support = None
    if moved.endswith("1") and moved[0]+"0" not in current:
        unknown = [r for r in rows if not any(same(r,o) for o in current.values())]
        if len(unknown)!=1 or unknown[0]["level"]!=1:
            raise Blocked("ambiguous_base")
        base,top = unknown[0],previous[moved]
        ratio = overlap(top["xy"],base["xy"])
        if (ratio<.5 or max(abs(x-y) for x,y in zip(top["xy"],base["xy"]))>.025
                or (skill=="aligned" and not near(base,top["xy"]))):
            raise Blocked("unsupported_offset")
        current[moved[0]+"0"] = base
        support = dict(top=moved,base=moved[0]+"0",overlap=ratio)
    if len(current)!=len(rows):
        raise Blocked("unexpected_object")
    return current,support
