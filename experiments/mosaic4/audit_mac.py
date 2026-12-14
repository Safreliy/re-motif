"""Recompute common MAC budgets and verify a fresh, truncated search (f653a2c)."""
import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
import numpy as np
from audit import ROOT,manifest,require
from stats import PRIMARY,DAG,key,records,check,describe,test_indices,bits,cost_table


def charges(row):
    c = 10 if row["task"]=="c10all" else 5
    n = c*row["k"]
    a = n*4//5
    f = 192
    # Exact polynomial for sum of squares in LU; bias term cancels the
    # subtracted diagonal in the two triangular multiplies.
    fixed = f*(f-1)*(2*f-1)//6 + c*f*f
    m = row["mac"]["M"]
    require(len(m)==32 and all(v>0 and v%64==0 for v in m),"Scalar graph costs")
    p = [n*cost+a*f*f+n*f*c+fixed for cost in m]
    q = [n*cost+n*f*f+n*f*c+fixed for cost in m]
    require(p==row["mac"]["P"] and q==row["mac"]["Q"],"Ridge/graph cost mismatch")
    return p,q


def dist(items):
    a = list(items)
    return dict(min=float(min(a)),median=float(np.median(a)),mean=float(np.mean(a)),max=float(max(a)))


def measure(left,right,base,plan,test):
    rows = [left,right]
    costs = list(map(charges, rows))
    limit,reserve = min(sum(p) for p,_ in costs),max(max(q) for _,q in costs)
    result = {}
    for row,(p,q) in zip(rows,costs):
        m = row["method"]
        ref = base[key(row)]
        for field in ("task","mode","source","support","seed","k"):
            require(row[field]==ref[field],field)
        info = row["mac"]
        count = max(i for i in range(1,33) if sum(p[:i])<=limit)
        require(row["adapt"]==dict(ref["adapt"],candidates=count),"Search settings")
        accuracy = check(row,plan,"test",test,candidate_budget=count)
        winner = row["log"]["winner"]
        used,refit = sum(p[:count]),q[winner]
        expected = dict(L=limit,H=reserve,count=count,used_search=used,left_search=limit-used,
                        used_refit=refit,left_refit=reserve-refit)
        for k,v in expected.items():
            if k in ("used_refit","left_refit") and k not in info:
                continue  # GPU enrich adds these to JSONL, not raw per-run JSON
            require(info[k]==v,f"Budget {k}")
        require(used<=limit and refit<=reserve,"MAC cap")
        result[m] = dict(accuracy=accuracy,baseline=100*ref["correct"]/ref["n"],count=count,
                         mac=used+refit,search=used,refit=refit,cap=limit+reserve,
                         fraction=(used+refit)/(limit+reserve),search_fraction=used/limit,
                         left_search=limit-used,left_refit=reserve-refit,
                         seconds=row["log"]["search_s"],
                         same_winner=int(winner==ref["log"]["winner"]),
                         same_scores=int(row["log"]["correct"]==ref["log"]["correct"][:count]),
                         same_predictions=int(row["pred"]==ref["pred"]))
    return result


def analyze(raw,original,prices=None):
    plan = manifest(ROOT/"manifest.json")
    test = test_indices(ROOT/"test.json",plan)
    base = {key(d):d for d in original}
    current = {}
    for d in raw:
        require(key(d) not in current,"Duplicate")
        current[key(d)] = d
        if prices is not None:
            row = prices[key(d)]
            require(row["n"] == d["n"] and row["reference_correct"] == d["correct"], "RTX reference")
            require(abs(row["correct"]-d["correct"]) <= row["disagree"], "Replay")
            head = 192 * (10 if d["task"] == "c10all" else 5)
            require(row["mac"] == head + d["mac"]["M"][d["log"]["winner"]], "Decoded graph MAC")
    ks = sorted({r["k"] for r in current.values()})
    require(set(ks) and set(ks)<={20,100},"Unexpected K")
    require(current.keys()==set(product((*PRIMARY,*DAG),test,ks,range(5),range(3))),"Missing MAC pairs")
    output = []
    for k,ds,(a,b) in product(ks,("c100","c10"),(PRIMARY,DAG)):
        points = defaultdict(dict)
        tasks = [t for t in test if plan["tasks"][t]["dataset"]==ds]
        for t,s,r in product(tasks,range(5),range(3)):
            l,h = [current[m,t,k,s,r] for m in (a,b)]
            cell = t,s,r
            result = measure(l,h,base,plan,test)
            for m in (a,b):
                for name,v in result[m].items():
                    points[m+"_"+name][cell] = v
                points[m+"_change_pp"][cell] = result[m]["accuracy"]-result[m]["baseline"]
            for name in ("accuracy","baseline"):
                points[name+"_pp"][cell] = result[a][name]-result[b][name]
            points["interaction_pp"][cell] = points["accuracy_pp"][cell]-points["baseline_pp"][cell]
            points["mac_ratio"][cell] = result[a]["mac"]/result[b]["mac"]
        output.append(dict(dataset=ds,k=k,a=a,b=b,
            metrics={n:describe(v) if n.endswith("_pp") else dist(v.values()) for n,v in points.items()}))
        if prices is not None:
            output[-1]["bits"] = {m:bits(points["accuracy_pp"],prices,m,k) for m in (a,b)}
    return output


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference",nargs="+",type=Path,required=True)
    p.add_argument("--capped",nargs="+",type=Path,required=True)
    p.add_argument("--costs",type=Path)
    a=p.parse_args()
    print(json.dumps(analyze(records(a.capped),records(a.reference),cost_table(a.costs) if a.costs else None),indent=2))
