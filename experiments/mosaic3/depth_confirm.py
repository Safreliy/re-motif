"""Frozen CPU hierarchy study. Explicit freeze ID required for official queries."""
import argparse
import gzip
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import re
import time

import numpy as np
import torch
from torch.nn import functional as F

import data
from depth_run import fit
from stats import interval


SOURCE = tuple(range(12))
TARGET = tuple(range(16,20))


@lru_cache(None)
def batch(root,tasks,shots=None,split="train",rep=0):
    assert tasks in (SOURCE,TARGET)
    assert split in ("train","val")
    if tasks == TARGET and split == "val":
        split = "test"
    group = []
    for k in tasks:
        x,y,ids = data.load(root,"cifar",k,split,shots,rep)
        pixels = torch.from_numpy(x).float().mean(1)/127.5-1
        pooled = F.adaptive_avg_pool2d(pixels,8).flatten(1)
        group.append((pooled,torch.from_numpy(y),data.idhash(ids)))
    x,y,h = zip(*group)
    return torch.stack(x),torch.stack(y),list(h)


def get(*args,**kwargs):
    return batch(*args,**kwargs)[:2]


@torch.no_grad()
def export(net,x,y):
    addr = net.hard("addr")
    width = net.hard("width") if net.level==1 and net.mixed else None
    preds = net(x,mode="hard").argmax(-1)
    counts = [torch.bincount(a*5+b,minlength=25).reshape(5,5).tolist() for a,b in zip(y,preds)]
    return dict(indices=addr.tolist(),width=None if width is None else width.tolist(),
                routes=net.hard("route").tolist(),head=net.head.tolist(),bias=net.bias.tolist(),
                pred=preds.tolist(),cm=counts)


def run(root,level,mixed,seed,freeze):
    start = time.monotonic()
    model,source = fit(root,level,mixed,seed,tasks=SOURCE,loader=get)
    lib = model.library()
    source["train_hash"] = batch(root,SOURCE,None,rep=0)[2]
    rows = []
    for rep in range(3):
        net,summary = fit(root,level,mixed,seed,lib,rep,tasks=TARGET,loader=get)
        assert all(torch.equal(v,lib[k]) for k,v in net.library().items())
        x,y,h = batch(root,TARGET,split="val")
        summary.update(train_hash=batch(root,TARGET,20,rep=rep)[2],query_hash=h,
                       model=export(net,x,y))
        rows.append(summary)
    return dict(freeze=freeze,level=level,mixed=mixed,seed=seed,source=source,
                library={k:v.tolist() for k,v in lib.items()},bits=model.bits(),transfer=rows,
                torch=torch.__version__,numpy=np.__version__,elapsed=time.monotonic()-start)


def path(root,level,mixed,seed):
    return root/f"cpu-{level}-{int(mixed)}-{seed}.json.gz"


def summarize(root):
    report,cubes = {},{}
    ids,freeze = {},set()
    for mixed in (False,True):
        for level in (1,2,3):
            key = f"L{level}"+("-mixed" if mixed else "")
            cube = np.full((4,5,3),np.nan)
            rows = []
            elapsed = 0.
            for i,seed in enumerate(range(200,205)):
                doc = json.loads(gzip.decompress(path(root,level,mixed,seed).read_bytes()))
                freeze.add(doc["freeze"])
                assert (doc["level"],doc["mixed"],doc["seed"]) == (level,mixed,seed)
                assert doc["source"]["steps"]==1000 and len(doc["transfer"])==3
                elapsed += doc["elapsed"]
                for rep,r in enumerate(doc["transfer"]):
                    assert r["rep"]==rep and r["steps"]==200 and r["error"]<1e-5
                    for name,h in (("source",doc["source"]["train_hash"]),("query",r["query_hash"]),
                                   (f"support{rep}",r["train_hash"])):
                        assert ids.setdefault(name,h)==h
                    for j,cm in enumerate(r["model"]["cm"]):
                        assert np.shape(cm)==(5,5) and np.all(np.sum(cm,1)==100)
                        assert np.trace(cm)==r["correct"][j]
                    cube[:,i,rep] = np.array(r["correct"])/5
                    rows.append(r)
            cubes[key] = cube
            report[key] = dict(acc=float(cube.mean()),by_task=cube.mean((1,2)).tolist(),
                               by_bank=cube.mean((0,2)).tolist(),bits=doc["bits"],elapsed=elapsed,
                               train=float(np.mean([r["train"] for r in rows])*100),
                               narrow=float(np.mean([r["narrow"] for r in rows])),
                               mac=float(np.mean([r["mac"] for r in rows])))
            for part in ("l2","l3"):
                if rows[0][part] is not None:
                    report[key][part] = {k:float(np.mean([r[part][k] for r in rows]))
                                         for k in ("types","entropy","repeated","across_tasks",
                                                   "across_layers","by_task")}
    assert len(freeze)==1
    pairs = [("L3","L1"),("L3","L2"),("L3-mixed","L1-mixed"),("L3-mixed","L2-mixed")]
    pairs += [(f"L{k}-mixed",f"L{k}") for k in (1,2,3)]
    return dict(freeze=freeze.pop(),results=report,contrasts={
        f"{a} vs {b}":interval(cubes[a]-cubes[b],family=7) for a,b in pairs})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("out",type=Path)
    parser.add_argument("--freeze")
    parser.add_argument("--summary",action="store_true")
    parser.add_argument("--seeds",nargs="+",type=int,default=list(range(200,205)))
    parser.add_argument("--mixed",nargs="+",type=int,choices=(0,1),default=[0,1])
    args = parser.parse_args()
    if args.summary:
        print(json.dumps(summarize(args.out),indent=2))
        return
    if not args.freeze or not re.fullmatch("[a-f0-9]{7,40}",args.freeze):
        parser.error("freeze commit required before scoring")
    torch.set_num_threads(1)
    args.out.mkdir(parents=True,exist_ok=True)
    for seed in args.seeds:
        assert seed in range(200,205)
        for flag in args.mixed:
            for k in (1,2,3):
                dst = path(args.out,k,flag,seed)
                if dst.exists():
                    old = json.loads(gzip.decompress(dst.read_bytes()))
                    assert old["freeze"]==args.freeze and old["seed"]==seed
                    assert old["level"]==k and old["mixed"]==bool(flag)
                    continue
                doc = run(args.root,k,bool(flag),seed,args.freeze)
                tmp = dst.with_suffix(".tmp")
                tmp.write_bytes(gzip.compress(json.dumps(doc,separators=(",",":")).encode(),mtime=0))
                tmp.replace(dst)
                print(dst,round(doc["elapsed"],2),hashlib.sha256(dst.read_bytes()).hexdigest(),flush=True)


if __name__=="__main__":
    main()
