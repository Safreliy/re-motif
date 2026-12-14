"""Cross-bank route specificity. No input images or query predictions.

Protocol: docs/mosaic3/export-identity-plan.md. The leading axes of every grid are
support replicate, task, bank, followed by layer and placement.
"""
import argparse
from base64 import b64decode
from itertools import combinations, permutations
from pathlib import Path
import gzip
import json
import numpy as np


def permutation_scale(blocks,reps):
    """All task relabellings per support, held fixed across banks."""
    by_rep=np.asarray(list(permutations(range(4))))
    order=np.indices((24,)*(reps-1),dtype=np.uint8).reshape(reps-1,-1)
    order=np.vstack([np.zeros((1,order.shape[1]),dtype=np.uint8),order])
    total=np.zeros(order.shape[1])
    for (r,s),dist in blocks.items():
        diag=dist[by_rep[:,None,:],by_rep[None,:,:]].sum(2)
        gap=(dist.sum()-4*diag)/12
        total+=gap[order[r],order[s]]
    total/=len(blocks)
    return dict(actual=float(total[0]),permutations=len(total),
                relabel_p025=float(np.quantile(total,.025)),relabel_p975=float(np.quantile(total,.975)))


def score(grid):
    R,T,B,L,W=grid.shape
    if not (T==4 and B>=2 and 2<=R<=5 and grid.min()>=0 and grid.max()<=3):
        raise ValueError("Expected four tasks, two or more banks, and integer routes")
    n=R*T*B
    rep,task,bank=np.indices((R,T,B)).reshape(3,-1)
    mask=(rep[:,None]!=rep[None,:])&(bank[:,None]!=bank[None,:])
    labels=np.eye(4)[task]
    # weights[i,t,j] selects training map j for query map i and class t.
    weights=mask[:,None,:]*labels.T
    denom=(R-1)*(B-1)
    if not np.all(weights.sum(2)==denom):raise ValueError("Unexpected candidate count")
    code=np.eye(4,dtype=np.float32)[grid]
    flat=code.reshape(n,-1)
    distances=(L*W-flat@flat.T).astype(float)
    hamming=np.einsum("ij,itj->it",distances,weights)/(denom*L*W)*100
    hist=code.sum(4).reshape(n,-1).astype(float)
    residual=denom*hist[:,None,:]-np.einsum("itj,jp->itp",weights,hist,optimize=True)
    count_distance=(residual**2).sum(-1)

    def accuracy(cost):
        hit=(cost==cost.min(axis=1,keepdims=True))
        correct=(hit*labels).sum(1)*100/hit.sum(1)
        cube=correct.reshape(R,T,B)
        return dict(accuracy=float(cube.mean()),task=cube.mean((0,2)).tolist(),
                    rep=cube.mean((1,2)).tolist(),ties=int((hit.sum(1)>1).sum()))

    matrix=distances.reshape(R,T,B,R,T,B)
    across=1-np.eye(B)
    blocks={(a,b):np.einsum("ijkl,jl->ik",matrix[a,:,:,b,:,:],across)*100/(B*(B-1)*L*W)
            for a,b in combinations(range(R),2)}
    reference=permutation_scale(blocks,R)
    gap=float((hamming*(1-labels)).sum(1).mean()/3-(hamming*labels).sum(1).mean())
    if abs(gap-reference["actual"])>1e-9:raise ValueError("Blocked gap mismatch")
    return dict(shape=list(grid.shape),hamming=accuracy(hamming),histogram=accuracy(count_distance),
                gap_pp=reference)


def frozen(folder,rep_count,seeds):
    # IDs encode queue, dataset, method, bank, support size, replicate and task.
    records={"fl":{},"hl":{}}
    with gzip.open(folder/"models.jsonl.gz","rt",encoding="utf8") as stream:
        for line in stream:
            m=json.loads(line)
            if m["route"]!="learned" or m["id"].split("_")[-3]!="20":continue
            _,method,seed,_,rep,task=m["id"].rsplit("_",5)
            key=int(rep),int(task),int(seed)
            if key in records[method]:raise ValueError("Duplicate")
            records[method][key]=(m["initial_routes"],m["routes"])
    result={}
    for method,rows in records.items():
        required={(r,t,s) for r in range(rep_count) for t in range(16,20) for s in seeds}
        if set(rows)!=required:raise ValueError(f"Bad grid in {folder} {method}")
        array=np.asarray([rows[k] for k in sorted(rows)],dtype=np.uint8)
        array=array.reshape(rep_count,4,len(seeds),2,8,64)
        result[method]={name:score(array[:,:,:,i]) for i,name in enumerate(("initial","final"))}
    return result


def disjoint(folder):
    out={}
    for method in ("fl","hl"):
        banks=[json.loads((folder/f"{method}-{s}.json").read_bytes()) for s in range(200,210)]
        out[method]={}
        for mode in ("ordinary","disjoint","half"):
            array=np.stack([np.frombuffer(b64decode(d["routes"][mode]),dtype=np.uint8)
                            .reshape(4,3,8,64) for d in banks])
            out[method][mode]=score(array.transpose(2,1,0,3,4))
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("docs",type=Path,help="docs/mosaic3")
    p.add_argument("out",type=Path)
    a=p.parse_args()
    base=a.docs/"operator"
    results=dict(main=frozen(base/"main",5,range(200,220)),
                 common=frozen(base/"common_init",3,range(200,205)),
                 validation=disjoint(a.docs/"export-disjoint"))
    a.out.write_text(json.dumps(results,indent=2,allow_nan=False)+"\n",encoding="utf8")
