"""Check rate-table denominators, caps and bootstrap summaries against raw counters."""
import argparse
import json
from pathlib import Path
from hashlib import sha256
from collections import Counter,defaultdict
import numpy as np
from audit import require
from stats import records,describe


def validate(ref,actual):
    for k in ("n","mean","lo","hi","lo_adj","hi_adj"):
        require(np.isclose(ref[k],actual[k],atol=1e-8,rtol=0),f"Rate {k}")


def inspect(folder,full):
    summary = json.loads((folder/"summary.json").read_text())
    reference = {(r["method"],r["task"],r["seed"],r["support"]):r for r in records(full)}
    groups = defaultdict(dict)
    missing = []
    for r in records([folder/"records.jsonl"]):
        ds,m,t,s,b,cap = [r[k] for k in ("dataset","method","task","seed","support","cap")]
        ref = reference[m,t,s,b]
        require(ref["k"]==100 and r["n"]==ref["n"],"K/n")
        group = groups[ds,cap,m]
        require((t,s,b) not in group,"Duplicate")
        group[t,s,b] = r
        if r["bits"] is None:
            missing.append([m,t,s,b,cap])
            continue
        require(0<=r["correct"]<=r["n"] and 0<r["bytes"]<=cap,"Cap")
        require(abs(r["correct"]-ref["correct"])<=r["changed"]+1,"Drift")
        if r.get("paths"):
            size = 0
            for kind,name in r["paths"].items():
                if not name:
                    continue
                payload = (folder/"models"/name).read_bytes()
                require(sha256(payload).hexdigest()+".nm4"==name,"Model hash")
                size += len(payload)/(16 if kind=="shared" else 1)
            require(size==r["bytes"],"Model bytes")
    acc = {}
    for row in summary["methods"]:
        name = row["dataset"],row["cap"],row["method"]
        group = groups[name]
        fits = {cell:r for cell,r in group.items() if r["bits"] is not None}
        require(len(group)==row["total"] and len(fits)==row["fits"],"Denominator")
        require(Counter(str(r["bits"]) for r in fits.values())==row["widths"],"Widths")
        require(np.isclose(np.mean([r["bytes"] for r in fits.values()]),row["bytes"]),"Average bytes")
        if len(fits)==len(group):
            acc[name] = {cell:100*r["correct"]/r["n"] for cell,r in fits.items()}
            validate(row["accuracy"],describe(acc[name]))
        else:
            require("accuracy" not in row,"Incomplete budget")
    for pair in summary["pairs"]:
        a,b = [acc[pair["dataset"],pair["cap"],pair[k]] for k in ("a","b")]
        require(a.keys()==b.keys(),"Unmatched")
        validate(pair,describe({c:a[c]-b[c] for c in a}))
    return dict(cells=sum(map(len,groups.values())),missing=missing,
                groups=len(groups),pairs=len(summary["pairs"]))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rate",type=Path)
    p.add_argument("full",nargs="+",type=Path)
    args=p.parse_args()
    print(json.dumps(inspect(args.rate,args.full),indent=2))
