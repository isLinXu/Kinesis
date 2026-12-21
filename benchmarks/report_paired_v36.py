"""Offline report generated from the same validated four-way matches as paired.csv."""
import argparse
import json
from benchmarks.summarize_paired_v36 import OUT, load, ARMS


def main(pages=False):
    groups = load()
    rows = []
    for (task,start),group in groups.items():
        ref = group["open"]
        rows.append(dict(task=task,start=start,instruction=ref["instruction"],known=ref["known"],
                         multi=len(ref["end_mm"])>1,
                         policies=[{k:group[a][k] for k in
                                    ("success","stable","steps","post","retries","trace","counts")}
                                   for a in ARMS]))
    template = (OUT.parents[1]/"report_paired_v36.html").read_text()
    data = json.dumps(rows,separators=(",",":"),ensure_ascii=False).replace("<",r"\u003c")
    html = template.replace("/*DATA*/[]",data)
    (OUT/"index.html").write_text(html)
    if pages:
        (OUT.parents[2]/"docs/jepa-v36.html").write_text(html)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pages", action="store_true", help="Also update the GitHub Pages report")
    main(parser.parse_args().pages)
