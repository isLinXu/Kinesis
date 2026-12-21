"""Make a self-contained, filterable report from the verified matched runs."""
import json
from benchmarks.summarize_paired_v35 import OUT, main as validate_and_write


def main():
    validate_and_write()
    data = [json.loads(p.read_text()) for p in sorted(OUT.glob("libero*.json"))]
    html = (OUT.parent.parent/"paired_v35_report.html").read_text()
    (OUT/"report.html").write_text(html.replace("/*EPISODES*/[]",
        json.dumps(data,ensure_ascii=False,separators=(",",":")).replace("<",r"\u003c")))


if __name__=="__main__":
    main()
