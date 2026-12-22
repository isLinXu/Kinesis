"""Generate paired tables and post-loss timing audit from validated results."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from jepa_lab.protocol_v45 import CORE,ARMS,BLIND,OUT
from jepa_lab.protocol_v33 import digest


def after_loss(row,loss):
    tick,j,phase,regained = loss
    events = [e for e in row["decisions45"] if e[1]==j and tick<e[0] and
              (regained is None or e[0]<=regained)]
    if not events:
        return "no_candidate"
    if any(e[-1] for e in events):
        return "granted"
    if all(e[3]>=.32 for e in events):
        return "contact"
    if all(e[3]<.32 for e in events):
        return "value"
    return "both"


def main():
    s = json.loads((OUT/"summary.json").read_text())
    d = json.loads((OUT/"diagnostics.json").read_text())
    assert d["lock"]==s["lock"]==digest(OUT/"manifest.json")
    idx = {}
    for suite,expected in s["files"].items():
        path = OUT/f"{suite}.json"
        if digest(path)!=expected:
            raise ValueError("Modified result")
        for r in json.loads(path.read_text())["episodes"]:
            idx[r["task"],r["init"],r["arm"]] = r
    with (OUT/"loss_audit.csv").open("w",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(["task","stream","arm","tick","slot","phase","regained","intervention","stable"])
        for (t,b,a),r in idx.items():
            if a in ("full","slip","slip_no_benefit","friction","delay"):
                for loss in r["history44"]:
                    w.writerow([t,b,a,*loss,after_loss(r,loss),r["stable"]])
    report = ["# JEPA v4.5 逐项评测表", "", "表内次数均按首次 / 持续成功排列。组合指冻结的 v4.4 physical_skills。", "",
              "## 双主对照", "", "净变化与区间以百分点计。区间按任务聚类重采样，逐布局 p 来自双侧精确 McNemar，任务级 p 来自整任务符号翻转。", "",
              "|策略|对照|指标|赢 / 输|净变化|95% 区间|逐布局 p|任务级 p|",
              "|---|---|---|---:|---:|---:|---:|---:|"]
    for name,key,stat in (("v4.5","primary","task_randomization"),("组合","combo","combo_randomization")):
        for a,x in s[key].items():
            for metric,v in x["differences"].items():
                report.append("|%s|%s|%s|%d / %d|%+.2f|%.2f 至 %.2f|%.6g|%.4f|"%
                              (name,a,"首次" if metric=="success" else "持续",v["gained"],v["lost"],100*v["delta"],
                               *(100*q for q in v["ci95"]),v["p"],d[stat][a][metric]["p"]))
    def counts(tasks,streams,a):
        return " / ".join(str(sum(idx[t,b,a][k] for t in tasks for b in streams)) for k in ("success","stable"))
    tasks = sorted(d["tasks"])
    report.extend(["","## 两起点消融与鲁棒性","","每个随机流含 40 项。开爪及低摩擦对照保留未触发扰动或未发生脱抓的回合。","","|配置|510|511|合计|","|---|---:|---:|---:|"])
    for a in ARMS:
        report.append("|"+a+"|"+"|".join(counts(tasks,streams,a) for streams in ([510],[511],[510,511]))+"|")
    report.extend(["","## 40 项任务","","每个策略每项 8 个起点。","","|任务|v4.1|v4.2|v4.3|v4.4|组合|v4.5|指令|","|---|---:|---:|---:|---:|---:|---:|---|"])
    for t in tasks:
        report.append("|"+t+"|"+"|".join(counts([t],BLIND,a) for a in (*CORE[1:],"full"))+"|"+idx[t,510,"full"]["instruction"]+"|")
    (OUT/"tables.md").write_text("\n".join(report)+"\n")


if __name__=="__main__":
    main()
