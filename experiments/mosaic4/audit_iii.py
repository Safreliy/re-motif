"""Compare post-t100 III HL with registered controls on identical task cells."""
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import argparse
import numpy as np
from audit import require,manifest,ROOT
from stats import describe,records,check,key,test_indices,cost_table,bits


def compare(source,exact,controls,cost):
    plan = manifest(ROOT/'manifest.json')
    test = test_indices(ROOT/'test.json',plan)
    path = ROOT.parents[1]/"experiments/mosaic3/model.py"
    h = sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    require(h=='a9841b50b3136b3c2440054bb543199f9f91101aca1780d5ee218570869e6813',"Historical III")
    fits = {}
    for row in source:
        s = row["seed"]
        require(row["method"]=="iii_exact_source" and s not in fits,"Source seed")
        require(row["steps"]==1000 and row["batch"]==64 and row["log"]["images"]==640000,"Source budget")
        require(row["log"]["hard_error"]<2e-4,"Source lowering mismatch")
        fits[s] = row
    require(set(fits)==set(range(5)),"Missing library")
    methods = ("free_grow","dag_grow","iii")
    baseline = {}
    for row in controls:
        if row["method"] in methods:
            require(key(row) not in baseline,"Repeated control")
            baseline[key(row)] = check(row,plan,"test",test)
    acc,adapt,errors = {},{},[]
    for row in exact:
        m,t,k,s,r = key(row)
        log = row["log"]
        require(m=="iii_exact" and (t,k,s,r) not in acc,"Repeated III")
        require(fits[s]["sha256"]==row["source_sha"] and fits[s]["checkpoint"]==row["source"],"Changed library")
        require(log["steps"]==200 and log["batch"]==128 and log["images"]==25600,"Adaptation budget")
        require(log["hard_error"]<2e-4,"Hard export")
        errors.append(log["hard_error"])
        acc[t,k,s,r] = check(row,plan,"test",test)
        adapt[t,k,s,r] = log["fit_s"]
        if key(row) in cost:
            entry=cost[key(row)]
            require(entry["n"]==row["n"] and abs(entry["correct"]-row["correct"])<=entry["disagree"],"Replay")
    ks = sorted({k for t,k,s,r in acc})
    require(ks and set(ks)<={100,20} and set(acc)==set(product(test,ks,range(5),range(3))),"Incomplete grid")
    output = []
    for k,ds in product(ks,("c100","c10")):
        points = {(t,s,r):v for (t,b,s,r),v in acc.items() if b==k and plan["tasks"][t]["dataset"]==ds}
        deltas = {m:describe({(t,s,r):v-baseline[m,t,k,s,r] for (t,s,r),v in points.items()}) for m in methods}
        output.append(dict(k=k,dataset=ds,accuracy=describe(points),iii_exact_minus=deltas,
            mean_fit_s=float(np.mean([adapt[t,k,s,r] for t,s,r in points])),bits=bits(points,cost,"iii_exact",k)))
    return dict(kernel_sha=h,source_s=sum(row["seconds"] for row in fits.values()),
                max_source_error=max(row["log"]["hard_error"] for row in fits.values()),
                max_export_error=max(errors),records=len(acc),groups=output)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--exact",nargs="+",type=Path,required=True)
    p.add_argument("--controls",nargs="+",type=Path,required=True)
    p.add_argument("--costs",type=Path)
    a = p.parse_args()
    print(json.dumps(compare(records([a.source]),records(a.exact),records(a.controls),cost_table(a.costs)),indent=2))
