"""Bounded, observation-driven scheduling for groups of partial-order goals."""
from functools import partial
import math
import re
from .interaction import Session, program
from .multitask import SITES
from .shape_world import ShapeWorld
from .visual_pick import Blocked


def groups(text):
    if not isinstance(text,str) or len(text)>500 or len(re.split("[+；;]",text))>12:
        raise ValueError("use one to twelve goals")
    result = []
    for part in re.split("[；;]",text):
        jobs = [program(clause)[0] for clause in part.split("+")]
        names = [color for _,color,_ in jobs]
        sides = [intent%2 for _,_,intent in jobs if intent!=4]
        if len(set(names))!=len(names) or len(set(sides))!=len(sides):
            raise ValueError("conflicting simultaneous goals")
        result.append(jobs)
    return result


def order(pending, xy, hand):
    """Search all legal permutations (at most 3!) for shortest transfer path."""
    if not pending:
        return 0., []
    best = math.inf, []
    for job in pending:
        _,color,task = job
        source = xy[color]
        dest = source if task==4 else SITES[task]
        if any(math.dist(pos,dest)<.119 for k,pos in xy.items() if k!=color):
            continue
        cost, rest = order([j for j in pending if j!=job], {**xy,color:dest}, dest)
        cost += math.dist(hand, source)+math.dist(source,dest)
        if cost < best[0]:
            best = cost, [job,*rest]
    return best


class GoalSession(Session):
    direct = True
    budget = 6000

    def parse_tasks(self,text):
        self.groups = groups(text)
        return [job for group in self.groups for job in group]

    def __init__(self,seed,text,fault=None,*,actor=None,masks=None):
        from .direct_vla import DirectActor
        super().__init__(seed,text,fault,actor=actor or DirectActor(),world=partial(ShapeWorld,masks=masks))

    def schedule(self):
        for n, group in enumerate(self.groups):
            pending = group.copy()
            while pending:
                rows = self.look(None)
                xy = {k:v["xy"] for k,v in rows.items()}
                _, plan = order(pending, xy, self.env.ee_pos[:2])
                if not plan:
                    raise Blocked("no_feasible_order")
                self.log.append(dict(task="plan",group=n,tick=self.ep.tick,
                                     order=[job[1] for job in plan]))
                yield plan[0]
                pending.remove(plan[0])


def audit(data):
    from .foundation_task import compare_trace
    if not data["events"] or data["events"][-1].get("policy")!="direct":
        raise ValueError("missing direct policy result")
    last = data["events"][-1]
    session = GoalSession(data["visual_seed"],last["prompt"],last["fault"],masks=last["masks"])
    result = session.run()
    compare_trace(data,result)
    return dict(verified=result["success"],settled=session.check(),completed=result["completed"],
                frames=len(session.frames),retries=session.retries)
