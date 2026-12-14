"""Agreement of existing class predictions, conditional on the archived runs."""
from argparse import ArgumentParser
from base64 import b64decode
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json
import numpy as np


def differences(pred):
    """Unordered pairs of runs, grouped by shared seed and/or support."""
    a=np.asarray(pred)
    if a.ndim!=3 or a.dtype.kind not in "ui" or min(a.shape[:2])<2 or a.shape[2]<1:
        raise ValueError("Expected integer [seed,rep,image]")
    s,r,n=a.shape
    total=s*r
    counts=np.array([r*s*(s-1)//2,s*r*(r-1)//2,total*(s-1)*(r-1)//2])
    same=np.zeros(3,dtype=np.int64)
    def pairs(x):
        return (x*(x-1)//2).sum()
    for k in np.unique(a):
        hits=a==k
        seed=pairs(hits.sum(axis=0))
        rep=pairs(hits.sum(axis=1))
        same+=[seed,rep,pairs(hits.sum(axis=(0,1)))-seed-rep]
    if np.any(same<0) or np.any(same>counts*n) or counts.sum()!=total*(total-1)//2:
        raise AssertionError("Invalid pair partition")
    return dict(pairs=counts.tolist(),disagree=(counts*n-same).tolist(),
                percent=(100*(counts*n-same)/(counts*n)).tolist())


def summary(grid,seeds,reps):
    from stats import interval
    shape=(4,seeds,reps,500)
    if len(grid)!=4*seeds*reps:raise ValueError("Incomplete data")
    a=np.array([grid[t,k,r] for t in range(16,20) for k in range(200,200+seeds)
                for r in range(reps)]).reshape(shape)
    groups=[differences(task) for task in a]
    values=np.array([x["percent"] for x in groups])
    delta=values[:,1]-values[:,0]
    # For rep changes only, runs are paired within a single seed. The
    # jackknife across seed averages equals the ordinary t interval here.
    by_seed=np.array([np.mean([100*np.mean(a[t,k,i]!=a[t,k,j])
                              for t in range(4) for i in range(reps) for j in range(i)])
                      for k in range(seeds)])
    if not np.isclose(by_seed.mean(),values[:,1].mean()):raise AssertionError("Mean changed")
    return dict(shape=shape,pairs=groups[0]["pairs"],by_task=groups,means=values.mean(axis=0).tolist(),
                rep_by_seed=interval(by_seed[None,:,None]),
                rep_minus_seed=interval(delta[:,None,None]))


def calculate(operator):
    from export_replay import logs
    grids=defaultdict(dict)
    libraries={}
    queries={}
    supports={}
    for folder,methods in [("main",("ff","fl","hf","hl")),("controls",("head","random_graph","rms")),
                           ("common_init",("fl","hl"))]:
        for row in logs(operator/folder):
            m=row["method"]
            if row["shot"]!=20 or m not in methods:continue
            if folder=="controls" and row["config"]["family"]!="control":continue
            if row["phase"]!="test" or not row["freeze"] or row["dataset"]!="cifar":
                raise ValueError("Unexpected data")
            t,s,r=row["task"],row["seed"],row["rep"]
            for bank,key,name in [(queries,t,"query"),(supports,(t,r),"support")]:
                digest=row[name]["ids_hash"]
                if bank.setdefault(key,digest)!=digest:raise ValueError("Data changed")
            raw=b64decode(row["pred_b64"],validate=True)
            if len(raw)!=500 or max(raw)>4 or sha256(raw).hexdigest()!=row["pred_hash"]:
                raise ValueError("Invalid predictions")
            if m in ("fl","hl"):
                h=row["library_hash"]
                if not h or libraries.setdefault((m,s),h)!=h:
                    raise ValueError("Mismatched library")
            key=m if folder!="common_init" else m+"_common"
            if (t,s,r) in grids[key]:raise ValueError("Duplicate cell")
            grids[key][t,s,r]=np.frombuffer(raw,np.uint8)
    if len(grids)!=9 or len(set(supports.values()))!=20:raise ValueError("Missing method or supports")
    for m in ("hl","fl"):
        grids[m+"_matched"]={k:v for k,v in grids[m].items() if k in grids[m+"_common"]}
    result={m:summary(z,5,3) if m.endswith(("_common","_matched")) else summary(z,20,5)
            for m,z in sorted(grids.items())}
    from stats import interval
    for m in ("fl","hl"):
        a,b=[np.array(result[m+k]["rep_by_seed"]["margins"]["seed"])
             for k in ("_matched","_common")]
        result[m+"_common"]["ordinary_minus_common"]=interval((a-b)[None,:,None])
        result[m+"_common"]["library_hashes"]=[libraries[m,s] for s in range(200,205)]
    return result


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("operator",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    result=calculate(a.operator)
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    for k,d in result.items():print(k,*[round(v,3) for v in d["means"]])
