"""Exploratory only, after original freeze. See depth-extra/PLAN.md, commit a9d683f."""
import argparse
import gzip
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

import data
from depth import Deep
from depth_confirm import batch, path, TARGET
from probe import seed_for
from stats import interval

MODES = ("rotate_l3","rotate_l2","rms")
FREEZE = "ec5a3f02d6bbf3097eaef9bbaa8c024947e6660e"


def replace(doc,variant):
    lib = {k:torch.tensor(v,dtype=torch.float32 if k=="bank" else torch.long)
           for k,v in doc["library"].items()}
    if variant=="original":
        return lib,0.
    assert doc["level"]==3
    if variant=="rms":
        rand = Deep(3,doc["mixed"],doc["seed"],[0]).library()
        rand["bank"] *= lib["bank"].norm(dim=1,keepdim=True)/rand["bank"].norm(dim=1,keepdim=True)
        torch.testing.assert_close(rand["bank"].norm(dim=1),lib["bank"].norm(dim=1))
        key = "pairs"
        return rand,float((rand[key]!=lib[key]).any(1).float().mean())
    if variant not in MODES:
        raise ValueError(variant)
    key = "defs" if variant=="rotate_l2" else "pairs"
    old = lib[key].clone()
    lib[key][:,1] = old[:,1].roll(1,0)
    changed = float((lib[key]!=old).flatten(1).any(1).float().mean())
    return lib,changed


def adapt(root,doc,shots,variant,rep):
    seed = doc["seed"]
    lib,changed = replace(doc,variant)
    x,y,h = batch(root,TARGET,shots,rep=rep)
    rng = torch.Generator().manual_seed(seed_for("batch",seed,rep,"cifar",TARGET,shots))
    ids = torch.randint(x.size(1),(200,4,128),generator=rng)
    task = torch.arange(4)[:,None]
    seeds = [seed_for("map","cifar",k,seed,rep) for k in TARGET]
    net = Deep(doc["level"],doc["mixed"],seed,seeds,lib)
    opt = torch.optim.Adam([dict(params=[p],lr=.1 if "logits" in n else .02)
                            for n,p in net.named_parameters()])
    tic = time.monotonic()
    for step in range(200):
        z,target = (x[task,ids[step]],y[task,ids[step]]) if shots==100 else (x,y)
        opt.zero_grad()
        pred = net(z,tau=.25**(step/199))
        loss = F.cross_entropy(pred.flatten(0,1),target.flatten())
        (loss*4).backward()
        opt.step()
    elapsed = time.monotonic()-tic
    q,labels,qh = batch(root,TARGET,split="val")
    assert qh==doc["transfer"][rep]["query_hash"]
    if shots==20:
        assert h==doc["transfer"][rep]["train_hash"]
    assert all(torch.equal(v,lib[k]) for k,v in net.library().items())
    with torch.no_grad():
        out = net(q,mode="hard")
        assert torch.isfinite(out).all() and (out-net(q)).abs().max()<1e-5
        predicted = out.argmax(-1)
        correct = (predicted==labels).sum(1)
        train = (net(x,mode="hard").argmax(-1)==y).float().mean(1)
    return dict(rep=rep,shots=shots,variant=variant,changed=changed,steps=200,elapsed=elapsed,
                train_hash=h,query_hash=qh,pred=predicted.tolist(),correct=correct.tolist(),
                train=train.tolist())


def score(doc,labels,position):
    n = np.full((3,4,3),np.nan)
    for rep,row in enumerate(doc):
        pred = np.array(row["model"]["pred"] if "model" in row else row["pred"])
        good = (pred==labels)
        assert np.array_equal(good.sum(1),row["correct"])
        n[:,:,rep] = good.mean(1)
        strict = np.delete(good[1],position).mean()
        n[2,1,rep] = strict
        if rep in {5:(),20:(1,),100:(1,2)}[row.get("shots",20)]:
            n[1,1,rep] = strict
    return 100*n


def cases(level):
    return [(5,"original"),(100,"original")]+([(20,k) for k in MODES] if level==3 else [])


def summary(args):
    images,y,ids = zip(*(data.load(args.root,"cifar",t,"test") for t in TARGET))
    position = int(np.flatnonzero(ids[1]==1357).item())
    labels = np.stack(y)
    comparisons = {}
    results = {}
    for mixed in (False,True):
        for level in (1,2,3):
            key = f"L{level}"+("-mixed" if mixed else "")
            keys = [(20,"original")]+cases(level)
            for shot,variant in keys:
                value = np.full((3,4,5,3),np.nan)
                changes = []
                train = []
                elapsed = []
                for i,seed in enumerate(range(200,205)):
                    base = args.models if (shot,variant)==(20,"original") else args.out
                    doc = json.loads(gzip.decompress(path(base,level,mixed,seed).read_bytes()))
                    assert (doc["seed"],doc["level"],doc["mixed"],doc["freeze"])==(seed,level,mixed,FREEZE)
                    rows = [r for r in doc["transfer"] if
                            (r.get("shots",20),r.get("variant","original"))==(shot,variant)]
                    assert [r["rep"] for r in rows]==[0,1,2]
                    train.extend(r["train"] for r in rows)
                    elapsed.extend(r["elapsed"] for r in rows)
                    changes.append(rows[0].get("changed",0.))
                    for row in rows:
                        assert row["steps"]==200
                        assert row["query_hash"]==[data.idhash(a) for a in ids]
                        assert row["train_hash"]==[data.idhash(data.ids_for(
                            args.root,"cifar",k,"train",shot,row["rep"])) for k in TARGET]
                    value[:,:,i] = score(rows,labels,position)
                tag = f"{key}/{shot}/{variant}"
                comparisons[tag] = value
                results[tag] = dict(mean=float(value[0].mean()),support=float(np.mean(train)*100),
                                    drop_support=float(value[1].mean()),drop_train=float(value[2].mean()),
                                    changed=float(np.mean(changes)),elapsed=float(sum(elapsed)))
    contrasts = {}
    def add(a,b,n):
        v = comparisons[a]-comparisons[b]
        contrasts[a+" vs "+b] = dict(interval(v[0],family=n),
                drop_support=float(v[1].mean()),drop_train=float(v[2].mean()))
    for shots in (5,100):
        pairs = [("L3","L1"),("L3","L2"),("L3-mixed","L1-mixed"),("L3-mixed","L2-mixed")]
        pairs += [(f"L{k}-mixed",f"L{k}") for k in (1,2,3)]
        for a,b in pairs:
            add(f"{a}/{shots}/original",f"{b}/{shots}/original",14)
    for k in ("L3","L3-mixed"):
        for variant in MODES:
            add(f"{k}/20/original",f"{k}/20/{variant}",6)
    return dict(results=results,contrasts=contrasts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("models",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--seeds",nargs="+",type=int,default=list(range(200,205)))
    parser.add_argument("--mixed",nargs="+",type=int,choices=(0,1),default=[0,1])
    parser.add_argument("--summary",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.summary:
        print(json.dumps(summary(args),indent=2))
        return
    args.out.mkdir(parents=True,exist_ok=True)
    for seed in args.seeds:
        assert seed in range(200,205)
        for flag in args.mixed:
            for k in (1,2,3):
                dst = path(args.out,k,flag,seed)
                if dst.exists():
                    raise FileExistsError(dst)
                doc = json.loads(gzip.decompress(path(args.models,k,flag,seed).read_bytes()))
                assert (doc["seed"],doc["level"],doc["mixed"],doc["freeze"])==(seed,k,bool(flag),FREEZE)
                rows = [adapt(args.root,doc,shot,variant,rep) for shot,variant in cases(k) for rep in range(3)]
                record = dict(seed=seed,level=k,mixed=bool(flag),freeze=FREEZE,exploratory=True,
                              torch=torch.__version__,transfer=rows)
                tmp = dst.with_suffix(".tmp")
                tmp.write_bytes(gzip.compress(json.dumps(record,separators=(",",":")).encode(),mtime=0))
                tmp.replace(dst)
                print(dst,sum(r["steps"] for r in rows),round(sum(r["elapsed"] for r in rows),2),flush=True)


if __name__=="__main__":
    main()
