"""Offline Panda lift calibration from independently replayed simulation episodes."""
from statistics import median
import json
from pathlib import Path

from .episode import replay


class LiftBank:
    def __init__(self, rows=()):
        self.rows = {}
        for row in rows:
            if (type(row["id"]) is not str or row["id"] in self.rows
                    or type(row["stable"]) is not bool or not isinstance(row["failures"],list)
                    or not isinstance(row["loads"],dict)
                    or any(not isinstance(k,str) or type(v) not in (int,float) or not 0<v<100
                           for k,v in row["loads"].items())):
                raise ValueError("Invalid or duplicate contact episode")
            self.rows[row["id"]] = row

    def ingest(self, episode):
        key = episode["episode_id"]
        if key in self.rows or episode.get("physics_version") != 3:
            raise ValueError("Need a new Panda simulation")
        audit = replay(episode)
        if audit["metrics"]["false_successes"]:
            raise ValueError("Unverified success")
        events = episode["events"]
        steps = [e for e in events if e["kind"]=="step"]
        if not steps or any("contacts" not in e.get("scene",{}) for e in steps):
            raise ValueError("Incomplete contact evidence")
        series = {}
        for e in steps:
            oid = e["state"]["held"]
            if oid and e["phase"]=="transit":
                series.setdefault(oid,[]).append(e["scene"]["contacts"][oid])
        ok = bool(audit.get("missions")) and all(m["stable"] and m["status"]=="succeeded"
                                                   for m in audit["missions"])
        failures = [e["detail"] for e in events if e["kind"] in ("failure","recovery")]
        self.rows[key] = dict(id=key, stable=ok, failures=failures,
                              loads={oid:median(seq) for oid,seq in series.items()
                                     if ok and len(seq)>=5 and not failures})
        return audit

    def thresholds(self):
        values = {}
        for row in self.rows.values():
            if row["stable"] and not row["failures"]:
                for oid,force in row["loads"].items():
                    values.setdefault(oid,[]).append(force)
        # Lower bound on measured total normal force, not a motor force command.
        return {k:round(min(20.,max(6.,.70*median(v))),3) for k,v in values.items()
                if len(v)>=2 and max(v)-min(v)<.25*median(v)}

    def save(self, path):
        with Path(path).open("x") as f:
            json.dump(dict(schema=1,physics_version=3,rows=list(self.rows.values())),f,indent=2,allow_nan=False)

    @classmethod
    def load(cls,path):
        data=json.loads(Path(path).read_text())
        if data.get("schema")!=1 or data.get("physics_version")!=3:
            raise ValueError("Incompatible lift memory")
        return cls(data["rows"])


def compare(old,new):
    """Require matched evaluation scenes and improvement without outcome regressions."""
    if not old or len(old)!=len(new) or len({r["scene"] for r in old})!=len(old):
        raise ValueError("Expected independent paired scenes")
    wins=0
    for a,b in zip(old,new):
        if a["scene"]!=b["scene"]:
            raise ValueError("Unmatched scenes")
        if (not b["stable"] or b["false_successes"] or b["recoveries"]>a["recoveries"]
                or b["peak_n"] > 1.05*a["peak_n"] or b["ticks"] > a["ticks"]*1.05):
            return "reject"
        wins+=int(not a["stable"] or b["ticks"]<a["ticks"] or b["recoveries"]<a["recoveries"])
    return "candidate" if wins>=2 else "retain"


def main():
    import argparse
    parser=argparse.ArgumentParser(description="Append replay-verified Panda episodes to a new memory file")
    parser.add_argument("episodes",nargs="+",type=Path)
    parser.add_argument("--base",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    bank=LiftBank.load(args.base) if args.base else LiftBank()
    for path in args.episodes:
        bank.ingest(json.loads(path.read_text()))
    bank.save(args.out)
    print(json.dumps(dict(episodes=len(bank.rows), thresholds=bank.thresholds()),indent=2))


if __name__=="__main__":
    main()
