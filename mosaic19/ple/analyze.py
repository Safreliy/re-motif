"""Summarize paired pilot interventions by document, enumerating 4**4 resamples."""
import csv
import hashlib
import itertools
import json
import statistics
import sys
from pathlib import Path


def main(root):
    sources = [root/f"ple_{t}.json" for t in ("pilot","local")]
    pilot,local = [json.loads(p.read_bytes()) for p in sources]
    dev = [d for d in pilot["docs"] if d["split"]=="dev"]
    layer = local["docs"]
    assert len(layer)==len(dev)==4 and pilot["train_unique"]==local["train_unique"]
    assert [(d["doc"],d["tokens"]) for d in dev]==[(d["doc"],d["tokens"]) for d in layer]
    assert all(d["metrics"]["exact"]==dict(ple=0,x=0,out=0,overlap=1,unchanged=1) for d in layer)
    for p in sources:
        print(p.name,hashlib.sha256(p.read_bytes()).hexdigest())
    print({k:sum(d[k] for d in dev) for k in ("tokens","unique","rows","train_hits")})
    print("median CPU ms",statistics.median(d["cpu_ms"] for d in dev))
    with Path("ple_dev.csv").open("w",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(["mode","table_bytes","row_rel","value_rel","ple_rel","x_rel","out_rel",
                    "overlap","unchanged","out_delta_q1","lo95","hi95"])
        for k,n in (pilot["bytes"]|local["bytes"]).items():
            if k=="q0":
                continue
            def mean(docs,metric):
                return statistics.mean(d["metrics"][k][metric] for d in docs) if k in docs[0]["metrics"] else ""
            vals = [mean(dev,m) for m in ("rel","value_rel")]
            vals.extend(mean(layer,m) for m in ("ple","x","out","overlap","unchanged"))
            if k in local["bytes"]:
                diffs = [d["metrics"][k]["out"]-d["metrics"]["q1"]["out"] for d in layer]
                boot = sorted(map(statistics.mean,itertools.product(diffs,repeat=4)))
                vals.extend([statistics.mean(diffs),boot[6],boot[-7]])
            w.writerow([k,n,*vals])


if __name__=="__main__":
    main(Path(sys.argv[1]))
