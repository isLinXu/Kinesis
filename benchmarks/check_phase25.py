"""Release checks requiring only the Python standard library and packaged evidence."""
import hashlib
import json
from pathlib import Path
import sys


def check(out):
    def require(ok,message):
        if not ok:
            raise ValueError(message)

    def read(name):
        return json.loads((out/(name+".json")).read_text())

    def digest(name):
        return hashlib.sha256((out/name).read_bytes()).hexdigest()

    plan = Path(__file__).with_name("plan25.json")
    spec = json.loads(plan.read_text())
    expected = hashlib.sha256(plan.read_bytes()).hexdigest()
    target = spec["target"]
    donors = {r["name"] for r in read("robots")}-{target}
    for arm,label in (("motion","motion_only"),("joint","adaptation")):
        train,result = read(arm),read(label)
        require(train["plan"]==result["protocol"]==expected,"changed protocol")
        require(train["cache"]==digest("robots.json"),"cache mismatch")
        require(set(train["donors"])==donors and len(donors)==3,"donor contamination")
        require([r["seed"] for r in train["runs"]]==spec["seeds"],"seed mismatch")
        require(result["target"]==target and result["shots"]==spec["shots"],"invalid target")
        require(len(result["models"])==len(train["runs"]),"missing model")
        for r,m in zip(train["runs"],result["models"]):
            require(r["file"]==m["file"] and digest(r["file"])==r["digest"]==m["digest"],"weight mismatch")
            require(digest(m["adapter"])==m["adapter_digest"],"adapter mismatch")
        previous = set()
        held = set(result["test_episodes"])
        for k in spec["shots"]:
            group = result["scores"][str(k)]
            ids = set(group["episodes"])
            require(len(ids)==k and previous<=ids and not ids&held,"bad episode split")
            require(set(map(int,group["per_episode"]))==held,"test coverage")
            previous = ids
    depth = read("depth")
    require(depth["weights"]==digest("joint.json"),"stale evaluation")
    require(train["depth"]["archive"]!=depth["source"]["archive"],"depth leakage")
    for key,record in (("rgbd_train",train["depth"]),("rgbd_test",depth["source"])):
        require(record["scene"]==spec[key] and record["max_skew"]<=.02,"alignment drift")
    for key in ("scenes","operations"):
        report = read(key)
        require(report["protocol"]==expected,"changed scenes")
        require([r["seed"] for r in report["rows"]]==list(range(*spec[key])),"incomplete scenes")
    for row in report["rows"]:
        require(row["passed"] and row["review"]["verified"]==row["success"],"operation mismatch")
        if row["fault"] in ("combo","reacquire"):
            require(row["review"]["resurveys"]>=2,"missing resurvey")
    fetch = read("fetch")
    groups = ("clean","monitor","miss","recover")
    for seed in range(253000,253256):
        i = (seed-253000)*4
        require([(r["seed"],r["mode"]) for r in fetch["rows"][i:i+4]]==[(seed,k) for k in groups],
                "missing paired Fetch trial")
    require(len(fetch["rows"])==1024,"unexpected Fetch runs")
    for name,rows in (("development",fetch["rows"][:512]),("held_out",fetch["rows"][512:])):
        for mode in groups:
            require(fetch["successes"][name][mode]==sum(r["success"] for r in rows if r["mode"]==mode),
                    "invalid Fetch score")
    return dict(target=target,frames=result["test_frames"],pairs=depth["source"]["pairs"],
                geometry=read("scenes")["measured"],operations=report["passed"],external=len(fetch["rows"]))


if __name__=="__main__":
    print(json.dumps(check(Path(sys.argv[1]))))
