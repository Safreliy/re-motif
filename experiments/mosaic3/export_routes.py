"""Task specificity and reuse from discrete maps, without query labels.

All comparisons stay within one frozen source library. The primary contrast
uses *different* support replicates on both sides. We average pair distances
before computing variation across bank seeds; pairs are not independent.
"""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import argparse
import json
import numpy as np
if __package__:
    from .export_replay import maps
    from .export import pack
    from .stats import interval
else:
    from export_replay import maps
    from export import pack
    from stats import interval


def difference(grid):
    """grid has dimensions [task, replicate, ...]; each trailing entry is a code."""
    t, r = grid.shape[:2]
    if min(t,r)<2:
        raise ValueError("Need two or more tasks and replicates")
    blocks=grid.reshape(t,r,-1)
    same, crossed, paired=[],[],[]
    for a in range(t):
        for x,y in combinations(range(r),2):
            same.append(float((blocks[a,x]!=blocks[a,y]).mean()))
    for a,b in combinations(range(t),2):
        for x in range(r):
            for y in range(r):
                value=float((blocks[a,x]!=blocks[b,y]).mean())
                (paired if x==y else crossed).append(value)
    means=[100*float(np.mean(i)) for i in (same,crossed,paired)]
    return dict(within=means[0],between=means[1],matched_rep=means[2],gap=means[1]-means[0])


def reuse(ids):
    """Types are exact ordered row-ID quadruples, even when definitions repeat."""
    t,r,l,w = ids.shape
    out=[]
    for rep in range(r):
        # Repetition measured within a single set of adapted tasks.
        _,inv,num=np.unique(ids[:,rep],return_inverse=True,return_counts=True)
        codes=inv.reshape(t,l,w)
        p=num/num.sum()
        unique=lambda a:np.bincount(a.ravel(),minlength=len(num))>0
        tasks=np.stack([unique(a) for a in codes]).sum(0)
        layers=np.stack([unique(a) for a in codes.transpose(1,0,2)]).sum(0)
        across=(tasks>=2)&(layers>=2)
        out.append(dict(types=len(p),entropy=float(-np.sum(p*np.log2(p))),
                        effective_types=float(np.exp(-np.sum(p*np.log(p)))),
                        top_share=100*float(p.max()),multi_task=int((tasks>=2).sum()),
                        multi_layer=int((layers>=2).sum()),both=int(across.sum()),
                        all_tasks=int((tasks==t).sum()),share_both=100*float(p[across].sum())))
    return {key:float(np.mean([z[key] for z in out])) for key in out[0]}


def one_bank(group):
    tasks=sorted({k[0] for k in group})
    reps=sorted({k[1] for k in group})
    ordered=[group[(t,r)] for t in tasks for r in reps]
    pack(ordered)  # byte-identical library, valid codes and common dimensions
    d=ordered[0]
    shape=(len(tasks),len(reps),d["L"],d["W"])
    def stack(key):
        return np.asarray([m[key] for m in ordered],dtype=np.int32)
    idx=stack("indices")
    rows=np.asarray(d["defs"])[idx] if d["hier"] else idx
    _, type_ids=np.unique(rows.reshape(-1,4),axis=0,return_inverse=True)
    types=type_ids.reshape(shape)
    initial,final=[stack(k).reshape(shape) for k in ("initial_routes","routes")]
    out=dict(initial=difference(initial),final=difference(final),structure=difference(types),
             reuse=reuse(types),changed=100*float((initial!=final).mean()))
    out["gap_change"]=out["final"]["gap"]-out["initial"]["gap"]
    if d["hier"]:
        out["addresses"]=reuse(idx.reshape(shape))
        out["unique_definitions"]=len(np.unique(np.asarray(d["defs"]).reshape(-1,4),axis=0))
    return out


def analyze(pairs, methods=("ff","fl","hf","hl"), shared_init=False):
    groups={k:defaultdict(dict) for k in methods}
    task_rep=None
    for r,m in pairs:
        key=r["method"]
        if key not in groups:
            continue
        cell=(r["task"],r["rep"])
        group=groups[key][r["seed"]]
        if cell in group or r["id"]!=m["id"]:
            raise ValueError("Duplicate or mismatched cell: "+r["id"])
        group[cell]=m
    result={}
    seeds=None
    for method,g in groups.items():
        if not g or (seeds is not None and seeds!=set(g)):
            raise ValueError("Missing or different bank seeds: "+method)
        seeds=set(g)
        by_bank={}
        for seed, cells in sorted(g.items()):
            if task_rep is not None and task_rep!=set(cells):
                raise ValueError("Unbalanced tasks and replicates")
            task_rep=set(cells)
            row=one_bank(cells)
            if shared_init and any(row["initial"].values()):
                raise ValueError("Initial routes differ despite shared initialization")
            by_bank[seed]=row
        def summary(key):
            return {name:float(np.mean([v[key][name] for v in by_bank.values()]))
                    for name in next(iter(by_bank.values()))[key]}
        means={k:summary(k) for k in ("initial","final","structure","reuse")}
        means["changed"]=float(np.mean([v["changed"] for v in by_bank.values()]))
        if "addresses" in next(iter(by_bank.values())):
            means["addresses"]=summary("addresses")
            means["unique_definitions"]=float(np.mean([v["unique_definitions"] for v in by_bank.values()]))
        gap=np.asarray([v["gap_change"] for v in by_bank.values()])
        result[method]=dict(mean=means,gap_change_across_banks=interval(gap[:,None,None]),banks=by_bank)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--pattern",default="*.json")
    parser.add_argument("--shared-init",action="store_true")
    parser.add_argument("--methods",nargs="+",default=["ff","fl","hf","hl"])
    args=parser.parse_args()
    result=analyze(maps(args.folder,args.pattern),args.methods,args.shared_init)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
