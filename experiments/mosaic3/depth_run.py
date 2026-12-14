"""Run CPU development studies of serial hierarchy. Source categories only."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from depth import Deep
from hierarchy import image_sets
from probe import images, seed_for


def usage(ids, size):
    """Reachable placements of each ID, by task and block."""
    hist = np.array([[np.bincount(row.ravel(), minlength=size) for row in task]
                     for task in ids.numpy()])
    counts = hist.sum(axis=(0,1))
    p = counts[counts>0]/counts.sum()
    return dict(types=int((counts>0).sum()), entropy=float(-(p*np.log2(p)).sum()),
                repeated=int((counts>=2).sum()),
                across_tasks=int(((hist.sum(1)>0).sum(0)>1).sum()),
                across_layers=int(((hist.sum(0)>0).sum(0)>1).sum()),
                by_task=(hist.sum(1)>0).sum(1).tolist(), counts=counts.tolist())


@torch.no_grad()
def inspect(net, x, y, q, labels):
    rows,width,l2,l3 = net.addresses()
    # With dense nonzero rows and output matrices all active private paths reach
    # a class via the anchored ports. Assert these conditions before counting.
    assert net.bank.ne(0).all() and net.head.ne(0).all()
    assert torch.isfinite(net.bank).all() and torch.isfinite(net.head).all()
    at = net(q,mode="hard")
    assert torch.isfinite(at).all()
    error = (at-net(q)).abs().max().item()
    assert error < 1.e-5
    correct = (at.argmax(-1)==labels).sum(-1)
    train = (net(x,mode="hard").argmax(-1)==y).float().mean(1)
    active = torch.ones_like(rows,dtype=torch.bool)
    active[...,0,1] = width==2
    row_count = torch.bincount(rows[active],minlength=net.K)
    return dict(correct=correct.tolist(),train=train.tolist(),error=error,
                live_rows=int((row_count>0).sum()),narrow=float((width==1).float().mean()),
                mac=(4*width.sum((1,2,3))+net.W*net.C).tolist(),
                l2=usage(l2,net.M) if l2 is not None else None,
                l3=usage(l3,net.D) if l3 is not None else None)


def fit(root, level, mixed, seed, lib=None, rep=0, tasks=None, loader=images):
    if tasks is None:
        tasks = tuple(range(8)) if lib is None else tuple(range(8,12))
    t = len(tasks)
    shots = None if lib is None else 20
    steps = 1000 if lib is None else 200
    x,y = loader(root,tasks,shots,rep=rep)
    q,labels = loader(root,tasks,split="val")
    rng = torch.Generator().manual_seed(seed_for("batch",seed,rep,"cifar",tasks,shots))
    ids = torch.randint(x.size(1),(steps,t,128),generator=rng)
    task = torch.arange(t)[:,None]
    seeds = [seed_for("map","cifar",k,seed,rep) for k in tasks]
    net = Deep(level,mixed,seed,seeds,lib)
    opt = torch.optim.Adam([dict(params=[p],lr=.1 if "logits" in k else .01 if k=="bank" else .02)
                            for k,p in net.named_parameters()])
    tic = time.monotonic()
    trace = []
    for step in range(steps):
        z,target = (x[task,ids[step]],y[task,ids[step]]) if lib is None else (x,y)
        opt.zero_grad()
        logits = net(z,tau=.25**(step/(steps-1)))
        loss = F.cross_entropy(logits.flatten(0,1),target.flatten())
        ((loss+net.penalty())*t).backward()
        opt.step()
        if step+1 in (1,10,50,steps//2,steps):
            trace.append(dict(step=step+1,loss=loss.item()))
    elapsed = time.monotonic()-tic
    summary = inspect(net,x,y,q,labels)
    summary.update(elapsed=elapsed,rep=rep,steps=steps,trace=trace)
    return net,summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("out",type=Path)
    parser.add_argument("--seeds",nargs="+",type=int,default=list(range(120,125)))
    parser.add_argument("--levels",nargs="+",type=int,default=[1,2,3])
    parser.add_argument("--mixed",nargs="+",type=int,default=[0,1])
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True,exist_ok=True)
    for rep in range(3):
        print(rep,image_sets(args.root,rep),flush=True)
    for seed in args.seeds:
        for flag in args.mixed:
            for k in args.levels:
                dst = args.out/f"depth-{k}-{flag}-{seed}.json"
                if dst.exists():
                    raise FileExistsError(dst)
                model,src = fit(args.root,k,bool(flag),seed)
                lib = model.library()
                transfer = [fit(args.root,k,bool(flag),seed,lib,rep)[1] for rep in range(3)]
                row = dict(level=k,mixed=bool(flag),seed=seed,source=src,transfer=transfer,
                           library={key:v.tolist() for key,v in lib.items()},
                           bits=model.bits(),torch=torch.__version__)
                tmp = dst.with_suffix(".tmp")
                tmp.write_text(json.dumps(row,separators=(",",":"))+"\n")
                tmp.replace(dst)
                print(dst,round(src["elapsed"],2),round(sum(r["elapsed"] for r in transfer),2),
                      round(sum(sum(r["correct"]) for r in transfer)/60,3),flush=True)


if __name__=="__main__":
    main()
