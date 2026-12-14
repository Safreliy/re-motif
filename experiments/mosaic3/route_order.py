"""Single-ranking sensitivity to simultaneous hard route substitutions. Plan ac02400."""
import argparse
import gzip
import json
from pathlib import Path
import time

import numpy as np
import torch

from local_ste import alternatives,gradients
from polish import METHODS,REPS,SEEDS,VALID,eval_batch,inputs,score
from polish_summary import metrics
from stats import interval


SIZES = (1,4,16,64)
ORDERS = ("max","min","random")


def rank(row,x,y,seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    choices = rng.integers(0,3,(8,64))
    random = rng.permutation(512)
    routes = row["routes"]
    proposal = np.take_along_axis(alternatives(routes),choices[...,None],axis=-1)[...,0]
    assert not np.any(proposal==routes)
    loss,g = gradients(row,x,y)
    delta = np.take_along_axis(g,proposal[...,None],axis=-1).ravel()
    orders = {"max":np.argsort(-delta,kind="stable"),"min":np.argsort(delta,kind="stable"),
              "random":random}
    return proposal,delta,orders,loss


def measure(archive,root):
    tic = time.monotonic()
    raw = []
    gradient_time = 0.
    for method in METHODS:
        for seed in SEEDS:
            for rep in REPS:
                x,y,support,ids = eval_batch(root,rep)
                for j,k in enumerate(VALID):
                    row,original,sha = inputs(archive,method,seed,rep,j)
                    assert original["ids"]==ids
                    sx,sy = x[j].numpy(),y[j].numpy()
                    rnd = 1860000+1000*seed+20*rep+k
                    start = time.monotonic()
                    proposal,d,orders,loss = rank(row,sx,sy,rnd)
                    gradient_time += time.monotonic()-start
                    # No query-dependent choice is possible after rank() returns.
                    q,t,held,query = eval_batch(root,None)
                    assert original["query"]==query and not held&support
                    batch = (sx,sy,q[j].numpy(),t[j].numpy())
                    baseline,pred = metrics(row,*batch)
                    assert abs(loss-baseline["support_ce"])<1.e-9
                    cells = {}
                    for order,indices in orders.items():
                        assert np.array_equal(np.sort(indices),np.arange(512))
                        for size in SIZES:
                            selection = indices[:size]
                            v = row["routes"].copy()
                            v.flat[selection] = proposal.ravel()[selection]
                            assert (v!=row["routes"]).sum()==size
                            scores,z = metrics(dict(row,routes=v),*batch)
                            delta = {key:scores[key]-baseline[key] for key in scores}
                            delta.update(predicted_ce=float(d[selection].sum()),
                                         disagreement=float(100*np.mean(z[100:]!=pred[100:])))
                            cells[order+str(size)] = delta
                    raw.append(dict(method=method,seed=seed,rep=rep,task=k,source=sha,rng=rnd,
                        support_ids=ids[j],query_ids=query[j],baseline=baseline,results=cells,
                        proposal=proposal.ravel().tolist(),gradient=d.tolist(),
                        first64={key:v[:64].tolist() for key,v in orders.items()}))
    return dict(raw=raw,elapsed=time.monotonic()-tic,ranking_seconds=gradient_time)


def summarize(data):
    by_method = {}
    contrasts = {}
    assert len(data["raw"])==120
    for m in METHODS:
        records = [r for r in data["raw"] if r["method"]==m]
        assert [(r["seed"],r["rep"],r["task"]) for r in records]==[
            (s,p,k) for s in SEEDS for p in REPS for k in VALID]
        cells = {}
        for name,metrics_ in records[0]["results"].items():
            cells[name] = {key:np.array([r["results"][name][key] for r in records]).reshape(
                5,3,4).transpose(2,0,1) for key in metrics_}
        baseline = {k:float(np.mean([r["baseline"][k] for r in records])) for k in records[0]["baseline"]}
        by_method[m] = dict(baseline=baseline,changes={
            label:{k:float(cube.mean()) for k,cube in v.items()} for label,v in cells.items()})
        for n in SIZES:
            for side in ("max","min"):
                delta = cells[side+str(n)]["query"]-cells["random"+str(n)]["query"]
                contrasts[m+"_"+side+str(n)] = interval(delta,16)
    return dict(methods=by_method,contrasts=contrasts,modifications=120*12,gradients=120,
                elapsed=data["elapsed"],ranking_seconds=data["ranking_seconds"])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root")
    p.add_argument("--archive",type=Path,default=Path("docs/mosaic3/rate-val"))
    p.add_argument("--out",type=Path,default=Path("docs/mosaic3/route-order"))
    p.add_argument("--summary",action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True,exist_ok=True)
    filename = args.out/"scores.json.gz"
    if not args.summary:
        dataset = measure(args.archive,args.root)
        temp = filename.with_suffix(".tmp")
        temp.write_bytes(gzip.compress(json.dumps(dataset,separators=(",",":"),allow_nan=False).encode(),mtime=0))
        temp.replace(filename)
    result = summarize(json.loads(gzip.decompress(filename.read_bytes())))
    (args.out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
