"""Verify accepted route changes and calculate held-out validation contrasts."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

from polish import (CUTS,EPS,METHODS,REPS,SEARCH,SEEDS,VALID,eval_batch,inputs,
                    load,pack,random_seed,score,winner)
import reference
from stats import interval


def states(before,r,strategy,seed,x,y):
    row = dict(before,routes=before["routes"].copy())
    initial = score(reference.infer(row,x),y)
    rng = np.random.Generator(np.random.PCG64(seed))
    exclude = set()
    accepted = trials = 0
    result = {}
    prev = initial[0]
    assert len(r["history"])==16
    for it,h in enumerate(r["history"],1):
        candidates = h["candidates"]
        assert len(candidates)==48 and np.isfinite(candidates).all()
        trials += len(candidates)
        keys = [l*64+j for l,j,b,_,_ in candidates]
        assert len(set(keys))==16 and not set(keys)&exclude
        if strategy=="uniform":
            expected = rng.choice(sorted(set(range(512))-exclude),size=16,replace=False)
            np.testing.assert_array_equal(expected,keys[::3])
        for key in set(keys):
            l,j = divmod(key,64)
            assert {u[2] for u in candidates if tuple(u[:2])==(l,j)}==set(range(4))-{row["routes"][l,j]}
        l,j,b,diff,_ = winner(candidates)
        assert h["accepted"]==(diff < -EPS)
        if h["accepted"]:
            row["routes"][l,j] = b
            exclude.clear()
            prev += diff
            accepted += 1
        else:
            exclude.update(keys)
        loss,correct = score(reference.infer(row,x),y)
        assert abs(loss-prev)<1.e-9 and abs(loss-h["loss"])<1.e-9 and correct==h["correct"]
        assert h["changed"]==np.count_nonzero(row["routes"]!=before["routes"])
        if it in CUTS:
            result[str(it)] = (dict(row,routes=row["routes"].copy()),accepted)
    assert (accepted,trials,r["gradients"])==(r["accepted"],r["trials"],16*int(strategy=="ste"))
    assert r["final_sha"]==sha256(pack([row])).hexdigest() and len(pack([row]))==len(pack([before]))
    return result


def metrics(row,x,y,q,target):
    z = reference.infer(row,np.concatenate((x,q)))
    train_ce,train_ok = score(z[:len(y)],y)
    ce,ok = score(z[len(y):],target)
    return dict(support=train_ok*100/len(y),support_ce=float(train_ce),query=ok*100/len(target),
                query_ce=float(ce)),z.argmax(1)


def run(root,archive,out):
    tic = time.monotonic()
    assert len(list(out.glob("search-*.json.gz")))==120
    stats = {}
    contrasts = {}
    raw = []
    total = Counter()
    q,yq,query_pixels,queries = eval_batch(root,None)
    for method in METHODS:
        records = []
        counts = {s:Counter() for s in SEARCH}
        for seed in SEEDS:
            for rep in REPS:
                x,y,pixels,ids = eval_batch(root,rep)
                assert not pixels&query_pixels
                for j,k in enumerate(VALID):
                    r = load(out/f"search-{method}-{seed}-{rep}-{k}.json.gz")
                    assert (r["method"],r["seed"],r["rep"],r["task"])==(method,seed,rep,k)
                    before,source,sha = inputs(archive,method,seed,rep,j)
                    assert (r["source"],r["rng"],r["ids"])==(sha,random_seed(seed,rep,k),ids[j])
                    assert source["query"]==queries and source["ids"]==ids
                    batch = (x[j].numpy(),y[j].numpy(),q[j].numpy(),yq[j].numpy())
                    base,pred = metrics(before,*batch)
                    total["fp32_differences"] += int(np.sum(pred!=np.array(
                        source["support_pred"][j]+source["pred"][j])))
                    record = {"base":base}
                    for strategy in SEARCH:
                        run = r["runs"][strategy]
                        for field in ("trials","accepted","gradients","elapsed","gradient_time"):
                            counts[strategy][field] += run[field]
                            total[field] += run[field]
                        for cut,(row,n) in states(before,run,strategy,r["rng"],*batch[:2]).items():
                            values,z = metrics(row,*batch)
                            values["accepted"] = n
                            values["changes"] = int((row["routes"]!=before["routes"]).sum())
                            values["disagreement"] = float(100*(z[100:]!=pred[100:]).mean())
                            record[strategy+cut] = values
                    records.append(record)
                    raw.append(dict(method=method,seed=seed,rep=rep,task=k,scores=record))
        cubes = {}
        for name,vals in records[0].items():
            cubes[name] = {k:np.array([r[name][k] for r in records]).reshape(
                len(SEEDS),len(REPS),4).transpose(2,0,1) for k in vals}
        stats[method] = dict(counts=counts,means={k:{v:float(x.mean()) for v,x in cells.items()}
                                                for k,cells in cubes.items()})
        for cut in CUTS:
            for a,b in (("ste","uniform"),("ste","base"),("uniform","base")):
                left = a+str(cut)
                right = b+str(cut) if b!="base" else b
                key = method+"_"+left+"-"+right
                contrasts[key] = {k:interval(cubes[left][k]-cubes[right][k],
                    2 if b=="uniform" and cut==16 and k=="query" else 1)
                    for k in ("query","query_ce","support","support_ce")}
    assert total["trials"]==184320 and total["gradients"]==1920
    return dict(methods=stats,total=total,contrasts=contrasts,records=raw,
                evaluation_seconds=time.monotonic()-tic)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root")
    p.add_argument("--archive",type=Path,default=Path("docs/mosaic3/rate-val"))
    p.add_argument("--out",type=Path,default=Path("docs/mosaic3/polish"))
    args = p.parse_args()
    torch.set_num_threads(1)
    result = run(args.root,args.archive,args.out)
    (args.out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
