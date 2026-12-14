"""Hard route polishing on support data only. Plan 26723a3."""
import argparse
from base64 import b64decode
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import torch

from entropy_codec import transcode
from episode_val import eval_batch,VALID
from episodes import save,load
from export import unpack,pack
from local_ste import Evaluator,gradients,alternatives,score,EPS
from rate_val import SEEDS,REPS


METHODS = ("fl","hl")
SEARCH = ("ste","uniform")
CUTS = (1,4,16)


def random_seed(seed,rep,k):
    return 930000+1000*seed+20*rep+k


def proposals(routes,exclude,rng,delta):
    available = np.flatnonzero(~exclude)
    if delta is None:
        return rng.choice(available,size=16,replace=False)
    alt = alternatives(routes)
    best = np.take_along_axis(delta,alt,axis=-1).min(-1).ravel()
    return available[np.argsort(best[available],kind="stable")[:16]]


def winner(candidates):
    # Tuple order explicitly resolves equal losses by layer, site, then route.
    return min(candidates,key=lambda x:(x[3],x[0],x[1],x[2]))


def search(so,row,x,y,strategy,seed):
    routes = row["routes"].copy()
    current = dict(row,routes=routes)
    engine = Evaluator(so,current,x,y)
    rng = np.random.Generator(np.random.PCG64(seed))
    exclude = np.zeros(routes.size,dtype=bool)
    history = []
    timer = time.monotonic()
    elapsed_grad = 0.
    for i in range(16):
        delta = None
        if strategy=="ste":
            t = time.monotonic()
            ce,delta = gradients(current,x,y)
            elapsed_grad += time.monotonic()-t
            assert abs(ce-engine.base)<1.e-9
        sites = proposals(routes,exclude,rng,delta)
        assert len(np.unique(sites))==16 and not exclude[sites].any()
        candidates = []
        for site in sites:
            l,j = divmod(int(site),64)
            for b in range(4):
                if b!=routes[l,j]:
                    diff,corr = engine.change(l,j,b)
                    candidates.append((l,j,b,float(diff),int(corr)))
        l,j,b,diff,corr = winner(candidates)
        accepted = diff < -EPS
        if accepted:
            routes[l,j] = b
            engine.initial[l,j] = engine.engine.src[l,j] = engine.sources[l,j,b]
            engine.base += diff
            engine.correct += corr
            exclude.fill(False)
        else:
            exclude[sites] = True
        history.append(dict(candidates=candidates,accepted=accepted,loss=float(engine.base),
                            correct=int(engine.correct),changed=int((routes!=row["routes"]).sum())))
    elapsed = time.monotonic()-timer
    assert len(pack([current]))==len(pack([row]))
    return dict(history=history,elapsed=elapsed,gradient_time=elapsed_grad,
                gradients=16 if strategy=="ste" else 0,trials=sum(len(h["candidates"]) for h in history),
                accepted=sum(h["accepted"] for h in history),final_sha=sha256(pack([current])).hexdigest())


def inputs(archive,method,seed,rep,j):
    record = load(archive/f"rate-{method}-{seed}-{rep}-0.json.gz")
    assert record["weight"]==0 and (record["method"],record["seed"],record["rep"])==(method,seed,rep)
    packet = record["packets"][j]
    assert packet["task"]==VALID[j]
    raw,_ = transcode(b64decode(packet["data"],validate=True),True)
    assert sha256(raw).hexdigest()==packet["sha"]
    row, = unpack(raw)
    assert pack([row])==raw
    assert row["route"]=="learned" and row["hier"]==(method=="hl") and (row["W"],row["L"])==(64,8)
    return row,record,packet["sha"]


def run(root,archive,so,out):
    for seed in SEEDS:
        for rep in REPS:
            x,y,_,ids = eval_batch(root,rep)
            for method in METHODS:
                for j,k in enumerate(VALID):
                    path = out/f"search-{method}-{seed}-{rep}-{k}.json.gz"
                    if path.exists():
                        continue
                    row,record,sha = inputs(archive,method,seed,rep,j)
                    assert record["ids"]==ids
                    rnd = random_seed(seed,rep,k)
                    runs = {s:search(so,row,x[j].numpy(),y[j].numpy(),s,rnd) for s in SEARCH}
                    assert sha256(pack([row])).hexdigest()==sha
                    save(path,dict(seed=seed,rep=rep,task=k,method=method,source=sha,rng=rnd,
                        ids=ids[j],runs=runs,elapsed=sum(r["elapsed"] for r in runs.values())))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root")
    p.add_argument("so",type=Path)
    p.add_argument("--archive",type=Path,default=Path("docs/mosaic3/rate-val"))
    p.add_argument("--out",type=Path,default=Path("docs/mosaic3/polish"))
    args = p.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    run(args.root,args.archive,args.so,args.out)
