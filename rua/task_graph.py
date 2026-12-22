"""Goal-directed dependency closure and discovery of reusable simulation macros."""
from collections import Counter, deque
from graphlib import TopologicalSorter, CycleError
from itertools import groupby
import json
from pathlib import Path


def schedule(requires, goals, done=()):
    """Iterative ancestor closure. Unrelated branches need not be executable."""
    pending, complete, graph = list(goals), set(done), {}
    while pending:
        node = pending.pop()
        if node in complete or node in graph:
            continue
        if node not in requires:
            raise ValueError("unknown prerequisite")
        graph[node] = [p for p in requires[node] if p not in complete]
        pending.extend(graph[node])
    try:
        return list(TopologicalSorter(graph).static_order())
    except CycleError as err:
        raise ValueError("cyclic dependencies") from err


def relations(rows):
    """Anonymous lower levels acquire visual identity only on exposure."""
    nodes, requires = {}, {}
    for col,row in enumerate(rows):
        depth = row["level"]
        if type(depth) is not int or depth<1:
            raise ValueError("invalid layer")
        for level in range(depth,0,-1):
            key = f"{col}/{level}"
            requires[key] = [] if level==depth else [f"{col}/{level+1}"]
            nodes[key] = dict(xy=row["xy"],rgb=row["rgb"] if level==depth else None)
    return dict(nodes=nodes,blocked_by=requires)


def decompose(graph, goals, buffers, done=()):
    """Reserve distinct sites for all goals and their remaining blockers."""
    order = schedule(graph["blocked_by"],goals,done)
    destinations = [tuple(xy) for xy in goals.values()]
    if len(set(destinations))!=len(destinations):
        raise ValueError("conflicting destinations")
    available = iter(dict.fromkeys(tuple(xy) for xy in buffers if tuple(xy) not in destinations))
    moves = []
    for key in order:
        site = goals[key] if key in goals else next(available,None)
        if site is None:
            raise ValueError("no_buffer")
        moves.append((key,list(site)))
    return moves


# Only controller primitives may be composed. Edges describe their state contracts.
EDGES = dict(approach=("free","above"),lower=("above","aligned"),
             close=("aligned","held"),lift=("held","raised"),
             carry=("raised","arrived"),place=("arrived","down"),
             release=("down","open"),retreat=("open","clear"),
             clear_view=("clear","free"),reopen=("lost","open"),
             handoff=("arrived","checking"),hold_check=("checking","raised"))
LIBRARY = Path(__file__).resolve().parents[1]/"benchmarks/results/phase13/skills.json"


def validate(program, start="free", end="free"):
    state = start
    if not program or len(program)>20:
        raise ValueError("invalid macro size")
    for action in program:
        before,after = EDGES[action] if action in EDGES else (None,None)
        if state!=before:
            raise ValueError("invalid skill composition")
        state = after
    if state!=end:
        raise ValueError("missing postcondition")


def discover(episodes):
    """Mine maximal repeated, state-changing runs between observation boundaries."""
    from .episode import replay
    counts, sources = Counter(), set()
    for ep in episodes:
        if ep["physics_version"] not in (7,8,9) or not replay(ep)["visual"]["verified"]:
            raise ValueError("unverified demonstration")
        seed = ep["visual_seed"]
        if seed in sources:
            raise ValueError("duplicate source")
        sources.add(seed)
        phases = []
        carried = None
        steps = (e for e in ep["events"] if e["kind"]=="step")
        for phase,events in groupby(steps,lambda e:e["phase"]):
            held = list(events)[-1]["state"]["held"]
            if phase=="close":
                carried = held
            if phase in ("close","lift","carry","handoff","place"):
                if not held or held!=carried:
                    raise ValueError("unsubstantiated grasp")
            elif phase!="hold_check" and held:
                raise ValueError("unexpected held object")
            phases.append(phase)
        for active,group in groupby(phases,lambda p:p!="settle"):
            if not active:
                continue
            run = list(group)
            if any(p not in EDGES for p in run):
                raise ValueError("unknown primitive")
            # A failed carry ends before reopening. Never learn across that boundary.
            if "reopen" in run:
                cut = run.index("reopen")
                if not cut or run[cut-1]!="hold_check":
                    raise ValueError("missing interrupted carry")
                validate(run[:cut],end="raised")
                run = run[cut:]
            validate(run, EDGES[run[0]][0])
            for i,p in enumerate(run):
                for j in range(i+2,len(run)+1):
                    if EDGES[p][0]!=EDGES[run[j-1]][1]:
                        counts[tuple(run[i:j])] += 1
    candidates = sorted((p for p,n in counts.items() if n>=2), key=lambda p:(-len(p),p))
    macros = {}
    for p in candidates:
        key = EDGES[p[0]][0]+"-"+EDGES[p[-1]][1]
        if key not in macros:
            macros[key] = dict(actions=list(p),support=counts[p])
    return dict(sources=sorted(sources),macros=macros)


def chain(library,start,end):
    """Find a shortest sequence of supported macros satisfying a state contract."""
    edges = {}
    for key,entry in library["macros"].items():
        if type(entry["support"]) is not int or entry["support"]<2:
            raise ValueError("insufficient evidence")
        before,after = key.split("-")
        actions = entry["actions"]
        validate(actions,before,after)
        # The planner inserts inspection stops separately, once a route is selected.
        if not set(actions).intersection(("handoff","hold_check","reopen")):
            edges.setdefault(before,[]).append((after,actions))
    queue = deque([(start,[])])
    seen = {start}
    while queue:
        state,actions = queue.popleft()
        if state==end:
            return actions
        for after,macro in edges.get(state,[]):
            if after not in seen:
                queue.append((after,actions+macro))
                seen.add(after)
    raise ValueError("no skill chain")


def compose(library, waypoint=False):
    pickup = chain(library,"free","raised")
    deposit = chain(library,"raised","free")
    program = pickup+(["carry","handoff","hold_check"] if waypoint else [])+deposit
    validate(program)
    if len(set(program))!=len(program)-int(waypoint):
        raise ValueError("unexpected primitive repetition")
    return program


if __name__=="__main__":
    import sys
    lib = discover(json.loads(Path(p).read_text()) for p in sys.argv[1:])
    compose(lib,True)
    print(json.dumps(lib,indent=2))
