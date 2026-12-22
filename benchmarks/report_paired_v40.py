"""Build a standalone comparison and optionally publish both reports under docs/."""
import argparse
import json
from pathlib import Path
from shutil import copyfile
from benchmarks.summarize_paired_v40 import ARMS, ORIGINAL, OUT, ROOT, load


def main(pages=False):
    pairs = load()
    fields = ("success","stable","post","steps","trace","retries","final")
    data = [dict(task=task,start=start,seed=g["full"]["seed"],instruction=g["full"]["instruction"],known=g["full"]["known"],
                 arms=[{k:g[a][k] for k in fields} for a in ARMS])
            for (task,start),g in pairs.items()]
    template = Path(__file__).with_suffix(".html").read_text()
    payload = json.dumps(data,separators=(",",":"),ensure_ascii=False).replace("<",r"\u003c")
    html = template.replace("/*PAIRS*/[]",payload)
    (OUT/"index.html").write_text(html)
    if pages:
        public = ROOT/"docs/jepa-v40"
        public.mkdir(exist_ok=True)
        (public/"index.html").write_text(html.replace("../v40/index.html","ablation.html").replace('href="tasks.csv"','href="paired_tasks.csv"'))
        copyfile(OUT/"paired.csv",public/"paired.csv")
        copyfile(OUT/"tasks.csv",public/"paired_tasks.csv")
        copyfile(OUT/"summary.json",public/"paired_summary.json")
        copyfile(ORIGINAL/"index.html",public/"ablation.html")
        for name in ("tasks.csv","summary.json"):
            copyfile(ORIGINAL/name,public/name)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pages",action="store_true")
    main(parser.parse_args().pages)
