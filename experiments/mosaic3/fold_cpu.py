"""Exact duplicate-row folding on support images. No fitting or query access."""
import argparse
from pathlib import Path
import json
import gzip

from bench_cpu import measure
from path_energy import support
from damage import records,Static
import numpy as np


def compare(obj,row,x,so,fold):
    ref = Static(so,obj,x)
    alt = Static(fold,obj,x)
    weights = ref.weights
    # Two independent equalities per placement, one per primitive.
    same = np.all(weights[...,0,:]==weights[...,1,:],axis=-1)
    hidden,outputs = (2-same).transpose(2,0,1)
    mac = int((hidden*(2+outputs)).sum()+obj["W"]*obj["C"])
    standard = 8*obj["L"]*obj["W"]+obj["W"]*obj["C"]
    a,b = ref(),alt()
    np.testing.assert_allclose(a,b,rtol=1e-9,atol=1e-9)
    result = dict(id=obj["id"],method=row["method"],mac=mac,standard=standard,
                  hidden_match=float(same[...,0].mean()),output_match=float(same[...,1].mean()),
                  max_error=float(np.max(np.abs(a-b))),
                  differences=int((a.argmax(1)!=b.argmax(1)).sum()))
    if row["seed"]==200 and row["rep"]==0:
        timers = {}
        for batch in (1,32,100):
            timers[str(batch)] = measure(dict(sparse=Static(so,obj,x[:batch]),
                                              folded=Static(fold,obj,x[:batch])))
        result["timings"] = timers
    return result


def summary(rows):
    assert len(rows)==1600
    report = {}
    for method in ("ff","fl","hf","hl"):
        group = [r for r in rows if r["method"]==method]
        timed = [r["timings"] for r in group if "timings" in r]
        assert len(group)==400 and len(timed)==4
        means = {k:float(np.mean([r[k] for r in group]))
                 for k in ("standard","mac","hidden_match","output_match")}
        timings = {}
        for b in ("1","32","100"):
            times = np.array([[t[b][k]["median"] for k in ("sparse","folded")] for t in timed])
            timings[b] = dict(sparse_us=float(np.median(times[:,0])),
                              folded_us=float(np.median(times[:,1])),
                              paired_ratio=float(np.median(times[:,0]/times[:,1])))
        report[method] = dict(**means,mac_saved=1.-means["mac"]/means["standard"],
                              max_error=max(r["max_error"] for r in group),
                              differences=sum(r["differences"] for r in group),timings=timings)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("main",type=Path)
    parser.add_argument("sparse")
    parser.add_argument("folded")
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    logs = {r["id"]:r for r in records(args.main/"logs.jsonl.gz") if r["shot"]==20}
    assert len(logs)==1600
    rows = []
    for net in records(args.main/"models.jsonl.gz"):
        if net["id"] not in logs:
            continue
        log = logs.pop(net["id"])
        x,ids = support(args.root,log["task"],log["rep"])
        assert ids==log["support"]["ids_hash"]
        rows.append(compare(net,log,x,args.sparse,args.folded))
        if len(rows)%200==0:
            print(len(rows),flush=True)
    assert not logs
    report = summary(rows)
    args.out.mkdir(parents=True,exist_ok=True)
    body = "".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows)
    (args.out/"raw.jsonl.gz").write_bytes(gzip.compress(body.encode(),mtime=0))
    (args.out/"summary.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
