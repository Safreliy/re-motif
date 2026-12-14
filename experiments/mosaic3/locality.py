"""Input locality study on CIFAR train 0–7 → 8–11. Plan 640ce8e."""
import argparse
import gzip
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from model import Mosaic
from probe import images,seed_for
from switches import SEEDS,REPS,TASKS,digest,library,ids

ROUTES = ("fixed","random","learned")


def permutations(path):
    choices = json.loads(path.read_text())
    expected = [list(range(64))]+[
        np.random.Generator(np.random.PCG64(i)).permutation(64).tolist() for i in range(31729,31732)]
    if choices!=expected:
        raise ValueError("permutation mismatch")
    return choices


def fit(root,table,seed,rep,p,route):
    x,y = images(root,TASKS,20,rep=rep)
    q,yq = images(root,TASKS,split="val")
    x = x[:,:,p].contiguous()
    q = q[:,:,p].contiguous()
    net = Mosaic(T=4,hier=True,route=route,library=table,
                 map_seed=[seed_for("map","cifar",k,seed,rep) for k in TASKS])
    start = digest(net.addr_logits.detach(),net.head.detach(),net.bias.detach())
    init = digest(net.route_logits.detach())
    opt = torch.optim.Adam([dict(params=[p],lr=.1 if n.endswith("logits") else .02)
                            for n,p in net.named_parameters()])
    tic = time.monotonic()
    for step in range(200):
        opt.zero_grad(set_to_none=True)
        z = net(x,tau=.25**(step/199))
        (F.cross_entropy(z.flatten(0,1),y.flatten())*4).backward()
        opt.step()
    seconds = time.monotonic()-tic
    with torch.no_grad():
        static = net.compile_hard()
        pred = static(q).argmax(-1)
        fit_pred = static(x).argmax(-1)
        assert torch.equal(net(q).argmax(-1),pred)
        routes = net.route_logits.argmax(-1)
        if route!="learned":
            assert torch.equal(routes,net.initial_routes)
        return dict(route=route,start=start,init=init,elapsed=seconds,steps=200,
            routes=routes.tolist(),initial=net.initial_routes.tolist(),
            pred=pred.tolist(),support_pred=fit_pred.tolist(),
            correct=(pred==yq).sum(1).tolist(),train=(fit_pred==y).sum(1).tolist(),
            hard=digest(net.addr_logits.argmax(-1),routes,net.head,net.bias))


def run(root,out,source,orders):
    samples = [ids(root,r) for r in REPS]
    for seed in SEEDS:
        table = library(source,seed)
        for rep in REPS:
            for index,p in enumerate(orders):
                f = out/f"locality-{seed}-{rep}-{index}.json.gz"
                if f.exists():
                    continue
                runs = {r:fit(root,table,seed,rep,p,r) for r in ROUTES}
                assert len({v["start"] for v in runs.values()})==1
                assert runs["random"]["init"]==runs["learned"]["init"]
                record = dict(seed=seed,rep=rep,p=p,torch=torch.__version__,samples=samples[rep],
                    library=digest(table["bank"],table["defs"]),runs=runs)
                tmp = f.with_suffix(".tmp")
                tmp.write_bytes(gzip.compress(json.dumps(record,separators=(",",":")).encode(),mtime=0))
                tmp.replace(f)
                print(f.name,round(sum(v["elapsed"] for v in runs.values()),3),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("--out",type=Path,default=Path("docs/mosaic3/locality"))
    parser.add_argument("--source",type=Path,default=Path("docs/mosaic3/probe"))
    parser.add_argument("--orders",type=Path,default=Path("docs/mosaic3/locality/orders.json"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    run(args.root,args.out,args.source,permutations(args.orders))
