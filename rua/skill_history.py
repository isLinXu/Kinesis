"""Evidence ledger for the offset-stack domain. Retirement never deletes a macro."""
import json
from pathlib import Path

HISTORY = Path(__file__).resolve().parents[1]/"benchmarks/results/phase14/history.json"
SKILLS = ("aligned","overlap")


def summarize(samples):
    states = {}
    seen = set()
    for sample in samples:
        name,seed,side,ok = sample
        if (name not in SKILLS or type(seed) is not int or not 0<=seed<1000000
                or type(side) is not int or side not in (0,1) or type(ok) is not bool
                or (seed,name) in seen):
            raise ValueError("duplicate or invalid skill evidence")
        seen.add((seed,name))
    for name in SKILLS:
        recent = [s for s in samples if s[0]==name][-8:]
        n = len(recent)
        wins = sum(s[3] for s in recent)
        state = "candidate"
        if n>=4 and len({s[2] for s in recent})==2:
            if wins/n>=.8:
                state = "active"
            elif wins/n<=.25:
                state = "retired"
        states[name] = dict(state=state,trials=n,wins=wins,score=(wins+1)/(n+2))
    return dict(domain="offset_pair_v9",samples=samples,states=states)


def choose(history):
    if summarize(history["samples"])!=history:
        raise ValueError("skill history mismatch")
    eligible = [k for k,v in history["states"].items() if v["state"]=="active"]
    if not eligible:
        raise ValueError("no validated transfer skill")
    return max(eligible,key=lambda k:history["states"][k]["score"])


def transfer():
    """Select a validated grounding policy and re-mined movement program together."""
    from .task_graph import compose, LIBRARY
    history = json.loads(HISTORY.read_text())
    policy = choose(history)
    skills = json.loads(HISTORY.with_name("skills.json").read_text())
    sources = {seed for name,seed,_,win in history["samples"] if name==policy and win}
    program = compose(skills)
    if (len(skills["sources"])<4 or not set(skills["sources"])<=sources
            or program!=compose(json.loads(LIBRARY.read_text()))):
        raise ValueError("incompatible transfer library")
    return policy,program


def learn(history,rows):
    if history!=summarize(history["samples"]):
        raise ValueError("invalid history")
    samples = list(history["samples"])
    for r in rows:
        # Camera outages are not evidence against a grasp/association skill.
        if r["fault"] not in (None,"shift","occlusion"):
            continue
        ok = r["success"]
        if (r["motion_authorized"] is not False or r["audit"]["verified"] is not ok
                or r["settled"] is not ok or r["audit"]["settled"] is not ok
                or (ok and (r["reason"]!="verified" or r["completed"]<4))):
            raise ValueError("contradictory evidence")
        if not ok and r["reason"]!="unsupported_offset":
            continue
        samples.append([r["skill"],r["seed"],r["selection"],ok])
    return summarize(samples)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch",type=Path)
    parser.add_argument("--previous",type=Path)
    a = parser.parse_args()
    prior = json.loads(a.previous.read_text()) if a.previous else summarize([])
    print(json.dumps(learn(prior,json.loads(a.batch.read_text())),indent=2))
