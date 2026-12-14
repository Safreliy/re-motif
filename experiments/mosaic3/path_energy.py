"""Explore gradient concentration of frozen maps on support inputs only."""
import argparse
from functools import lru_cache
import gzip
import json
import os
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[var]="1"

import numpy as np

import data
import reference
from bench_cpu import Dense
from damage import records


@lru_cache(None)
def support(root,task,rep):
    x,_,ids = data.load(root,"cifar",task,"train",20,rep)
    pooled = (x.astype(np.float32).mean(1)/127.5-1).reshape(100,8,4,8,4).mean((2,4))
    return np.asarray(pooled.reshape(100,64),dtype=np.float64),data.idhash(ids)


def jacobian(net,x):
    graph = Dense(net,x)
    stages = []
    z = x
    for a,b in zip(graph.a,graph.b):
        for w in (a,b):
            z = np.tanh(z@w.T)
            stages.append((w,z))
    centered = graph.head-graph.head.mean(0)
    deriv = np.broadcast_to(centered,(len(x),*centered.shape))
    for w,outputs in reversed(stages):
        deriv = ((deriv*(1-outputs[:,None]**2)).reshape(-1,w.shape[0])@w).reshape(len(x),-1,w.shape[1])
    saturated = [float((np.abs(v)>.95).mean()) for _,v in stages]
    return deriv,saturated


def check(net,x,jac):
    direction = np.random.default_rng(206).normal(size=x.shape)
    direction /= np.linalg.norm(direction,axis=1,keepdims=True)
    step = 1.e-6
    slopes = (reference.infer(net,x+step*direction)-reference.infer(net,x-step*direction))/(2*step)
    slopes -= slopes.mean(1,keepdims=True)
    analytic = (jac*direction[:,None,:]).sum(2)
    np.testing.assert_allclose(slopes,analytic,atol=1.e-6,rtol=1.e-5)
    return float(np.max(np.abs(slopes-analytic)))


def describe(energy):
    e = np.atleast_2d(energy)
    mass = e.sum(1,keepdims=True)
    p = np.divide(e,mass,out=np.zeros_like(e),where=mass!=0)
    q = (p*p).sum(1)
    n = np.divide(1.,q,out=np.zeros_like(q),where=q!=0)
    n90 = np.where(q==0,0,1+(np.sort(p,axis=1)[:,::-1].cumsum(1)<.9).sum(1))
    return float(n.mean()),float(n90.mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("main",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    logs = {r["id"]:r for r in records(args.main/"logs.jsonl.gz") if r["shot"]==20}
    assert len(logs)==1600
    rows,errors = [],{}
    for net in records(args.main/"models.jsonl.gz"):
        if net["id"] not in logs:
            continue
        r = logs.pop(net["id"])
        method = r["method"]
        x,digest = support(args.root,r["task"],r["rep"])
        assert digest==r["support"]["ids_hash"]
        jac,saturated = jacobian(net,x)
        if method not in errors:
            errors[method] = check(net,x,jac)
        e = (jac**2).sum(1)
        assert np.isfinite(e).all()
        avg,n90 = describe(e)
        collective,collective90 = describe(e.mean(0))
        rows.append(dict(id=r["id"],method=method,n_image=avg,n90_image=n90,
                         n_support=collective,n90_support=collective90,
                         positive_inputs=int((e.sum(0)>0).sum()),saturation=saturated))
        if len(rows)%200==0:
            print(len(rows),flush=True)
    assert not logs
    report = {}
    for method in ("ff","fl","hf","hl"):
        group = [r for r in rows if r["method"]==method]
        assert len(group)==400
        keys = ("n_image","n90_image","n_support","n90_support")
        report[method] = dict(mean={k:float(np.mean([r[k] for r in group])) for k in keys},
                              minimum_positive=min(r["positive_inputs"] for r in group),
                              directional_error=errors[method],
                              saturation=np.mean([r["saturation"] for r in group],axis=0).tolist())
    args.out.mkdir(exist_ok=True,parents=True)
    raw = "".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows)
    (args.out/"scores.jsonl.gz").write_bytes(gzip.compress(raw.encode(),mtime=0))
    (args.out/"summary.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
