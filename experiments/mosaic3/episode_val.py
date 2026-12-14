"""12→4 validation-only reciprocal source episodes. Plan 61c9246."""
import argparse
from functools import lru_cache
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

import data
from episodes import (N_PAIRS,INNER,TRAINED,calibrate,update,optimizer,objective,save,load,
                      digest,rms)
from model import Mosaic
from probe import seed_for

TRAIN = tuple(range(12))
VALID = tuple(range(12,16))
SEEDS = range(610,620)
REPS = range(5)
METHODS = TRAINED+("rms","rms_rows")


def pixel_key(im):
    return hashlib.sha256(im.tobytes()).digest()


@lru_cache(None)
def eval_batch(root,rep):
    query = rep is None
    batches,labels,hashes,ids = [],[],set(),[]
    for k in VALID:
        x,y,idx = data.load(root,"cifar",k,"val" if query else "train",
                            None if query else 20,0 if query else rep)
        ids.append(data.idhash(idx))
        hashes.update(pixel_key(im) for im in x)
        pooled = F.adaptive_avg_pool2d(torch.from_numpy(x).float().mean(1)/127.5-1,8)
        batches.append(pooled.flatten(1))
        labels.append(torch.from_numpy(y))
    return torch.stack(batches),torch.stack(labels),hashes,ids


@lru_cache(None)
def source(root):
    held = eval_batch(root,None)[2]
    exclude = set(held)
    for rep in REPS:
        support = eval_batch(root,rep)[2]
        assert not held & support
        exclude.update(support)
    groups,ids,inputs,labels = [],[],[],[]
    for k in TRAIN:
        x,y,idx = data.load(root,"cifar",k,"train")
        rows = [[] for _ in range(5)]
        for i,im in enumerate(x):
            key = pixel_key(im)
            if key in exclude or idx[i] in data.VAL_COLLISIONS:
                continue
            exclude.add(key)
            rows[y[i]].append(i)
        assert min(map(len,rows))>=360
        groups.append(rows)
        ids.append(idx)
        pooled = F.adaptive_avg_pool2d(torch.from_numpy(x).float().mean(1)/127.5-1,8)
        inputs.append(pooled.flatten(1))
        labels.append(torch.from_numpy(y))
    return torch.stack(inputs),torch.stack(labels),groups,np.stack(ids)


def schedule(root,seed):
    x,y,groups,ids = source(root)
    idx = np.empty((8,9,2,len(TRAIN),5,20),dtype=np.int64)
    for task,classes in enumerate(groups):
        for fine,rows in enumerate(classes):
            rng = np.random.Generator(np.random.PCG64(seed_for("episode-data",seed,task,fine)))
            pools = rng.permutation(rows)[:360].reshape(2,180)
            for epoch in range(8):
                for side in range(2):
                    idx[epoch,:,side,task,fine,:] = rng.permutation(pools[side]).reshape(9,20)
    batches = idx.reshape(N_PAIRS,2,len(TRAIN),100)
    global_ids = ids[np.arange(len(TRAIN))[:,None],batches]
    for side in range(2):
        ref = np.sort(global_ids[:9,side].ravel())
        assert len(np.unique(ref)) == 10800
        for epoch in range(1,8):
            assert np.array_equal(ref,np.sort(global_ids[9*epoch:9*epoch+9,side].ravel()))
    assert len(np.unique(global_ids[:9])) == 21600
    return x,y,torch.from_numpy(batches),data.idhash(global_ids)


def init(seed,ep,side,shared=None):
    m = Mosaic(T=len(TRAIN),hier=True,route="learned",seed=seed,
               map_seed=[seed_for("ep-map",seed,ep,side,k) for k in TRAIN])
    if shared is not None:
        m.bank,m.def_logits = shared
    return m


def train(root,seed,method):
    if method not in TRAINED:
        raise ValueError(method)
    x,y,batches,idhash = schedule(root,seed)
    base = init(seed,0,0)
    before = base.library()
    shared = (base.bank,base.def_logits)
    libopt = torch.optim.Adam([dict(params=[shared[0]],lr=.01),dict(params=[shared[1]],lr=.1)])
    history = []
    t = torch.arange(len(TRAIN))[:,None]
    tic = time.monotonic()
    for ep,idx in enumerate(batches):
        if ep==0 or method!="persistent":
            pair = [init(seed,ep,side,shared) for side in (0,1)]
            opts = [optimizer(net) for net in pair]
        start = digest(*(p for net in pair for p in (net.addr_logits,net.route_logits,net.head,net.bias)))
        data_pair = [(x[t,i],y[t,i]) for i in idx]
        inner = calibrate(pair,opts,data_pair)
        outer = update(pair,libopt,data_pair,ep,method=="reset_query")
        history.append(dict(ep=ep,start=start,inner=inner,outer=outer,rms=rms(shared[0]).item()))
    elapsed = time.monotonic()-tic
    assert all(libopt.state[p]["step"].item()==N_PAIRS for p in shared)
    table = base.library()
    return dict(method=method,seed=seed,ids=idhash,init=digest(before["bank"],before["defs"]),
        torch=torch.__version__,elapsed=elapsed,steps_map=2*INNER*N_PAIRS,steps_library=N_PAIRS,
        history=history,bank=table["bank"].tolist(),defs=table["defs"].tolist())


def frozen(out,seed,method):
    parent = "reset_query" if method.startswith("rms") else method
    r = load(out/f"source-{seed}-{parent}.json.gz")
    assert (r["seed"],r["method"])==(seed,parent)
    table = dict(bank=torch.tensor(r["bank"]),defs=torch.tensor(r["defs"]))
    if method in TRAINED:
        return table
    first = init(seed,0,0).library()
    if method=="rms":
        first["bank"] *= rms(table["bank"])/rms(first["bank"])
    elif method=="rms_rows":
        length = lambda b:b.norm(dim=1,keepdim=True)
        first["bank"] *= length(table["bank"])/length(first["bank"])
    else:
        raise ValueError(method)
    return first


def transfer(root,table,seed,rep,head):
    x,y,_,ids = eval_batch(root,rep)
    q,yq,_,query = eval_batch(root,None)
    net = Mosaic(T=4,seed=seed,head=head,hier=True,route="learned",library=table,
                 map_seed=[seed_for("map","cifar",k,seed,rep) for k in VALID])
    init_head = digest(net.head,net.bias)
    start = digest(net.addr_logits,net.route_logits)
    named = list(net.named_parameters())
    if not head:
        assert set(name for name,_ in named)=={"addr_logits","route_logits"}
    opt = torch.optim.Adam([dict(params=[p],lr=.1 if "logits" in n else .02) for n,p in named])
    tic = time.monotonic()
    for i in range(200):
        opt.zero_grad(set_to_none=True)
        loss,_ = objective(net,(x,y),.25**(i/199),False)
        loss.backward()
        opt.step()
    elapsed = time.monotonic()-tic
    assert digest(net.bank,net.defs)==digest(table["bank"],table["defs"])
    assert head or init_head==digest(net.head,net.bias)
    with torch.no_grad():
        static = net.compile_hard()
        pred = static(q).argmax(-1)
        fit = static(x).argmax(-1)
        assert torch.equal(pred,net(q).argmax(-1))
        live = [len(torch.unique(a)) for a in net.addr_logits.argmax(-1)]
    return dict(seed=seed,rep=rep,head=head,library=digest(net.bank,net.defs),
        start=start,init_head=init_head,ids=ids,query=query,steps=200,elapsed=elapsed,
        pred=pred.tolist(),support_pred=fit.tolist(),correct=(pred==yq).sum(1).tolist(),
        support=(fit==y).sum(1).tolist(),live=live,
        map_hash=digest(net.addr_logits.argmax(-1),net.route_logits.argmax(-1),net.head,net.bias))


def run(root,out,seeds):
    for head in (True,False):
        kind = "trained" if head else "fixed"
        for seed in seeds:
            for method in METHODS:
                src = out/f"source-{seed}-{method}.json.gz"
                if method in TRAINED and not src.exists():
                    save(src,train(root,seed,method))
                table = frozen(out,seed,method)
                for rep in REPS:
                    path = out/f"{kind}-{seed}-{method}-{rep}.json.gz"
                    if path.exists():
                        result = load(path)
                        assert (result["seed"],result["rep"],result["method"],result["head"]) == (
                            seed,rep,method,head)
                        assert result["library"] == digest(table["bank"],table["defs"])
                    else:
                        result = transfer(root,table,seed,rep,head)
                        result.update(method=method)
                        save(path,result)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root")
    p.add_argument("--out",type=Path,default=Path("docs/mosaic3/episode-val"))
    p.add_argument("--seeds",type=int,nargs="+",choices=SEEDS,default=SEEDS)
    args = p.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    run(args.root,args.out,args.seeds)
