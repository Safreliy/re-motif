"""Reciprocal source episodes on CIFAR official train, categories 0..11 only.

Protocol a134eb8. Each source episode has two maps per task sharing a library.
The query method crosses data sides only for the library gradients.
"""
import argparse
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

import data
from hierarchy import image_sets
from model import Mosaic
from probe import images, seed_for

SOURCE = tuple(range(8))
TRANSFER = tuple(range(8,12))
SEEDS = tuple(range(510,518))
TRAINED = ("persistent","reset_support","reset_query")
METHODS = TRAINED + ("rms",)
N_PAIRS = 72
INNER = 10


def digest(*tensors):
    h = hashlib.sha256()
    for a in tensors:
        if isinstance(a,torch.Tensor):
            a = a.detach().cpu().numpy()
        h.update(np.asarray(a).tobytes())
    return h.hexdigest()


@lru_cache(None)
def source_ids(root):
    unique = set()
    groups, original = [], []
    for task in SOURCE:
        x, y, ids = data.load(root,"cifar",task,"train")
        original.append(ids)
        selected = [[] for _ in range(5)]
        for i, (image,label,idx) in enumerate(zip(x,y,ids)):
            key = hashlib.sha256(image.tobytes()).digest()
            if idx in data.VAL_COLLISIONS or key in unique:
                continue
            unique.add(key)
            selected[int(label)].append(i)
        assert min(map(len,selected)) >= 360
        groups.append(selected)
    return groups,np.stack(original)


def schedule(root,seed):
    groups, original = source_ids(root)
    idx = np.empty((8,9,2,8,5,20),dtype=np.int64)
    for task, classes in enumerate(groups):
        for fine, rows in enumerate(classes):
            rng = np.random.Generator(np.random.PCG64(seed_for("episode-data",seed,task,fine)))
            pools = rng.permutation(rows)[:360].reshape(2,180)
            for epoch in range(8):
                for side in range(2):
                    idx[epoch,:,side,task,fine,:] = rng.permutation(pools[side]).reshape(9,20)
    batches = idx.reshape(N_PAIRS,2,len(SOURCE),100)
    ids = original[np.arange(len(SOURCE))[:,None],batches]
    for side in range(2):
        reference = np.sort(ids[:9,side].ravel())
        assert len(np.unique(reference)) == 7200
        for epoch in range(1,8):
            assert np.array_equal(reference,np.sort(ids[9*epoch:9*epoch+9,side].ravel()))
    assert len(np.unique(ids[:9])) == 14400
    return torch.from_numpy(batches), data.idhash(ids)


def new_map(seed,ep,side,shared=None):
    net = Mosaic(T=len(SOURCE),hier=True,route="learned",seed=seed,
                 map_seed=[seed_for("ep-map",seed,ep,side,t) for t in SOURCE])
    if shared is not None:
        net.bank,net.def_logits = shared
    return net


def optimizer(net):
    return torch.optim.Adam([dict(params=[getattr(net,name)],lr=lr)
        for name,lr in (("addr_logits",.1),("route_logits",.1),("head",.02),("bias",.02))])


def mode(net,library):
    for name,p in net.named_parameters():
        p.requires_grad_((name in ("bank","def_logits")) == library)
        p.grad = None


def objective(net,batch,tau,library):
    x,y = batch
    z = net(x,tau=tau)
    loss = F.cross_entropy(z.flatten(0,1),y.flatten())
    total = loss + (net.penalty() if library else 0.)
    return total*net.T,loss.detach().item()


def calibrate(maps,opts,batches):
    losses = []
    for net,opt,batch in zip(maps,opts,batches):
        mode(net,library=False)
        for step in range(INNER):
            opt.zero_grad(set_to_none=True)
            total,value = objective(net,batch,.25**(step/(INNER-1)),False)
            total.backward()
            opt.step()
        losses.append(value)
    return sum(losses)/2


def update(maps,opt,batches,ep,cross):
    for net in maps:
        mode(net,library=True)
    opt.zero_grad(set_to_none=True)
    losses = []
    for side,net in enumerate(maps):
        total,value = objective(net,batches[side ^ int(cross)],.25**(ep/(N_PAIRS-1)),True)
        (total/2).backward()
        losses.append(value)
    opt.step()
    return sum(losses)/2


def rms(bank):
    return bank.detach().square().mean().sqrt()


def train(root,seed,method):
    if method not in TRAINED:
        raise ValueError(method)
    batches, idhash = schedule(root,seed)
    x,y = images(root,SOURCE)
    source = new_map(seed,0,0)
    shared = source.bank,source.def_logits
    init = source.library()
    libopt = torch.optim.Adam([dict(params=[shared[0]],lr=.01),dict(params=[shared[1]],lr=.1)])
    history = []
    t0 = time.monotonic()
    for ep,indices in enumerate(batches):
        if ep == 0 or method!="persistent":
            maps = [new_map(seed,ep,side,shared) for side in (0,1)]
            opts = [optimizer(net) for net in maps]
        start = digest(*(p for net in maps for p in (net.head,net.bias,net.addr_logits,net.route_logits)))
        pairs = [(x[np.arange(8)[:,None],ix],y[np.arange(8)[:,None],ix]) for ix in indices]
        inner = calibrate(maps,opts,pairs)
        outer = update(maps,libopt,pairs,ep,method=="reset_query")
        defs = shared[1].detach().argmax(-1)
        history.append(dict(ep=ep,init=start,support_before_last=inner,outer_ce=outer,
            bank_rms=float(rms(shared[0])),switches=int((defs!=init["defs"]).flatten(1).any(1).sum()),
            bank_grad=shared[0].grad.norm().item(),def_grad=shared[1].grad.norm().item()))
    elapsed = time.monotonic()-t0
    lib = source.library()
    assert libopt.state[shared[0]]["step"].item() == N_PAIRS
    assert libopt.state[shared[1]]["step"].item() == N_PAIRS
    return dict(method=method,seed=seed,ids=idhash,init=digest(init["bank"],init["defs"]),
        torch=torch.__version__,elapsed=elapsed,steps_map=2*INNER*N_PAIRS,steps_library=N_PAIRS,
        history=history,bank=lib["bank"].tolist(),defs=lib["defs"].tolist())


def frozen(record,method):
    lib = dict(bank=torch.tensor(record["bank"]),defs=torch.tensor(record["defs"]))
    if method == "rms":
        assert record["method"] == "reset_query"
        start = new_map(record["seed"],0,0).library()
        start["bank"] *= rms(lib["bank"])/rms(start["bank"])
        return start
    assert record["method"] == method
    return lib


def transfer(root,lib,seed,rep):
    x,y = images(root,TRANSFER,20,rep=rep)
    q,labels = images(root,TRANSFER,split="val")
    net = Mosaic(T=4,hier=True,route="learned",seed=seed,library=lib,
        map_seed=[seed_for("map","cifar",k,seed,rep) for k in TRANSFER])
    frozen_hash = digest(lib["bank"],lib["defs"])
    start = digest(net.head,net.bias,net.addr_logits,net.route_logits)
    opt = optimizer(net)
    tic = time.monotonic()
    for step in range(200):
        opt.zero_grad(set_to_none=True)
        loss,_ = objective(net,(x,y),.25**(step/199),False)
        loss.backward()
        opt.step()
    sec = time.monotonic()-tic
    assert digest(net.bank,net.defs)==frozen_hash
    with torch.no_grad():
        hard = net.compile_hard()
        pred = hard(q).argmax(-1)
        support = hard(x).argmax(-1)
        assert torch.equal(pred,net(q).argmax(-1))
        live = [len(torch.unique(a)) for a in net.addr_logits.argmax(-1)]
        maps = [{k:v for k,v in net.export(i).items() if k in
                 ("indices","routes","head","bias")} for i in range(4)]
    return dict(seed=seed,rep=rep,library=frozen_hash,start=start,steps=200,elapsed=sec,
        live=live,correct=(pred==labels).sum(1).tolist(),support=(support==y).sum(1).tolist(),
        pred=pred.tolist(),maps=maps)


def checks(root):
    groups = []
    for rep in range(3):
        overlap = image_sets(root,rep)
        ids = {name:[data.idhash(data.ids_for(root,"cifar",t,split,shots,rep)) for t in TRANSFER]
                for name,split,shots in (("support","train",20),("query","val",None))}
        groups.append(dict(rep=rep,overlap=overlap,ids=ids))
    return groups


def save(path,record):
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(json.dumps(record,separators=(",",":"),allow_nan=False).encode(),mtime=0))
    tmp.replace(path)
    print(path.name,round(record["elapsed"],3),flush=True)


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def run(root,out,seeds):
    meta = checks(root)
    for seed in seeds:
        for method in METHODS:
            label = "reset_query" if method=="rms" else method
            path = out/f"source-{seed}-{label}.json.gz"
            if not path.exists():
                save(path,train(root,seed,label))
            record = load(path)
            assert (record["method"],record["seed"]) == (label,seed)
            table = frozen(record,method)
            for rep in range(3):
                dest = out/f"transfer-{seed}-{method}-{rep}.json.gz"
                if dest.exists():
                    prev = load(dest)
                    assert prev["sample"] == meta[rep] and prev["library"]==digest(table["bank"],table["defs"])
                else:
                    result = transfer(root,table,seed,rep)
                    result.update(method=method,sample=meta[rep])
                    save(dest,result)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("--out",type=Path,default=Path("docs/mosaic3/episodes"))
    parser.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True,exist_ok=True)
    run(args.root,args.out,args.seeds)
