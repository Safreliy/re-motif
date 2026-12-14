"""Recompute full/partial spatial readout contrasts on held-out source (4190dec)."""
import argparse
from itertools import product
import json
from pathlib import Path
from statistics import mean

import numpy as np

from audit import ROOT,require
from audit_blocks import SHA
from stats import records,describe


READOUTS = ("base","projected","full")
ARMS = ("fold_grow","fold_static","flat_patch")
GRID = list(product(range(5),range(3)))


def ident(row):
    return tuple(row[name] for name in ("mode","method","task","k","seed","support"))


def check(row, ref, plan):
    mode,m,t,k,s,r = ident(row)
    hashes = plan["tasks"][t]["sha256"]
    require(row["n"] == 1200 and row["plan_sha"] == SHA and row["split"] == "source_fold", "Fold")
    require(row["query_sha"]==hashes["query"] and row["support_sha"]==hashes["support"][str(k)][str(r)],
            "Sample lists")
    require(t in plan["blocks"][row["block"]]["recipients"], "Training leakage")
    if ref is not None:
        for name in ("source","source_sha","table_sha","adapt_seed"):
            require(row[name] == ref[name], "Reference "+name)
    else:
        require(mode=="flat" and m=="flat_patch" and s is None, "Flat identity")
    require(set(row["pool"])==set(READOUTS), "Readouts")
    out = {}
    for read,res in row["pool"].items():
        f = 768 if read=="full" else 192
        require(res["F"]==f and res["head_bits"]==(f+1)*160 and res["pool_bits"]==2, "Analytic bits")
        require(res["projection_mac"]==(768 if read=="projected" else 0), "Projection")
        p = np.asarray(res["pred"])
        require(p.shape==(1200,) and p.dtype.kind in "iu" and 0<=p.min() and p.max()<5, "Labels")
        hits = int((p==np.repeat(np.arange(5),240)).sum())
        require(hits==res["hits"], "Top-1")
        out[read] = hits/12
        if ref is None:
            require(res["correct"]==[] and res["winner"] is None, "Selection in flat")
        else:
            scores = res["correct"]
            require(len(scores)==32 and 0<=min(scores)<=max(scores)<=k and
                    res["winner"]==int(np.argmax(scores)), "Selection")
            if read=="base":
                require(scores==ref["log"]["correct"] and res["winner"]==ref["log"]["winner"]
                        and res["pred"]==ref["pred"], "Base mismatch")
    return out


def summary(points, plan, mode, k, reads=READOUTS):
    tasks = sorted(plan["tasks"])

    def group(names, grid=GRID):
        out = {}
        for arm in ARMS:
            flat = arm=="flat_patch"
            pairs = sorted({(None if flat else s,r) for s,r in grid})
            values = [points["flat" if flat else mode,arm,t,k,s,r] for t in names for s,r in pairs]
            out[arm] = {read:mean(v[read] for v in values) for read in reads}
        grow,static,raw = (out[m] for m in ARMS)
        for key,l,r in (("growth",grow,static),("grow_flat",grow,raw),("static_flat",static,raw)):
            out[key] = {read:l[read]-r[read] for read in reads}
        for values in out.values():
            for read in reads[1:]:
                values[read+"_minus_base"] = values[read]-values["base"]
        return out

    total = group(tasks)
    cells = {pair:group(tasks,[pair]) for pair in GRID}
    ci = {}
    for field,metrics in total.items():
        ci[field] = {}
        for metric,value in metrics.items():
            values = {p:row[field][metric] for p,row in cells.items()}
            if field=="flat_patch":
                values = {(r,):values[0,r] for r in range(3)}
            result = describe(values)
            require(abs(result["mean"]-value)<1e-8, "Weighting")
            ci[field][metric] = [result["lo"], result["hi"]]
    return dict(mode=mode,k=k,overall=total,conditional95=ci,per_task={t:group([t]) for t in tasks},
                per_block=[dict(block=b["block"],tasks=b["recipients"],**group(b["recipients"]))
                           for b in plan["blocks"]])


def audit(base, runs):
    plan = json.loads((ROOT/"source_fold.json").read_text())
    refs = {ident(r):r for r in records(base) if r["method"]!="fold_source"}
    modes,ks = ("dag","spatial"),(100,20)
    expected = set(product(modes,ARMS[:2],plan["tasks"],ks,range(5),range(3)))
    require(refs.keys()==expected, "Reference grid")
    expected.update(product(["flat"],["flat_patch"],plan["tasks"],ks,[None],range(3)))
    points = {}
    for row in records(runs):
        key = ident(row)
        require(key not in points and key in expected, "Wrong or duplicate cell")
        points[key] = check(row,refs.get(key),plan)
    require(points.keys()==expected, "Incomplete grid")
    return dict(cells=len(points),predictions=len(points)*3600,base_replayed=len(refs)*1200,
                groups=[summary(points,plan,m,k) for m,k in product(modes,ks)])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",nargs=2,type=Path,required=True)
    parser.add_argument("--runs",nargs=3,type=Path,required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.base,args.runs),indent=2))
