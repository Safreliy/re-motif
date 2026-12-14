"""Single-link derivatives vs finite changes. No use of official test data (3f6203f)."""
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
from damage import Static
from export import unpack
from model import Mosaic
from probe import seed_for
import reference
from stats import interval

EPS = 1e-8
VAL = (12,13,14,15)
MAIN = (16,17,18,19)
SEEDS = range(200,205)
METHODS = ("fl","hl")


def mixed_loss(row,x,y,p):
    """Extend a hard route linearly to four source coefficients on the simplex."""
    h = torch.as_tensor(x,dtype=torch.double)
    w = row["W"]
    weights = torch.as_tensor(reference.decode(row),dtype=torch.double)
    for l,uv in enumerate(weights):
        d = 1 << (l%4)
        offsets = (d,2 if d==1 else 1,w//4+1,w//2+1)
        ports = torch.stack([h.roll(-s,1) for s in offsets],-1)
        second = (ports*p[l]).sum(-1)
        z = (h[:,:,None]*uv[:,0,:,0] + second[:,:,None]*uv[:,0,:,1]).tanh()
        v = z[:,:,:1]*uv[:,1,:,0] + z[:,:,1:]*uv[:,1,:,1]
        h = ((v[:,:,0] + v[:,:,1].roll(d,1))/2**.5).tanh()
    scores = h @ torch.tensor(row["head"],dtype=torch.double) + torch.tensor(row["bias"],dtype=torch.double)
    return F.cross_entropy(scores,torch.as_tensor(y,dtype=torch.long))


def gradients(row,x,y):
    routes = torch.tensor(np.asarray(row["routes"]),dtype=torch.long)
    p = F.one_hot(routes,4).double().requires_grad_()
    loss = mixed_loss(row,x,y,p)
    g, = torch.autograd.grad(loss,p)
    delta = g - g.gather(-1,routes.unsqueeze(-1))
    return float(loss.detach()),delta.numpy()


def score(logits,y):
    s = logits - logits.max(axis=1,keepdims=True)
    ce = np.log(np.exp(s).sum(1))-s[np.arange(len(y)),y]
    return ce.mean(),int((logits.argmax(1)==y).sum())


@lru_cache(None)
def inputs(root,k,query=False):
    if query and k not in VAL:
        raise ValueError("queries restricted to validation")
    x,y,ids = data.load(root,"cifar",k,"val" if query else "train",None if query else 20,0)
    hashes = {hashlib.sha256(im.tobytes()).digest() for im in x}
    if query:
        _,_,support_id,support_hash = inputs(root,k)
        assert not np.intersect1d(support_id,ids).size and not (support_hash & hashes)
    h = F.adaptive_avg_pool2d(torch.from_numpy(x).float().mean(1)/127.5-1,8)
    return h.flatten(1).numpy(),y,ids,hashes


def initial(folder,method,seed):
    models = []
    for k in MAIN:
        blob = (folder/f"main_cifar_{method}_{seed}_20_0_{k}.nm3").read_bytes()
        row, = unpack(blob)
        assert (row["hier"],row["route"],row["W"],row["L"]) == (method=="hl","learned",64,8)
        for key in ("bank","defs") if row["hier"] else ("bank",):
            if models:
                assert np.array_equal(row[key],models[0][key])
        models.append(row)
    return models


def fit_validation(root,method,seed,row):
    library = {"bank":torch.tensor(row["bank"])}
    if row["hier"]:
        library["defs"] = torch.tensor(row["defs"],dtype=torch.long)
    net = Mosaic(T=4,W=64,L=8,K=16,M=8,seed=seed,hier=method=="hl",route="learned",
        map_seed=[seed_for("map","cifar",k,seed,0) for k in VAL],library=library)
    opt = torch.optim.Adam([dict(params=[p],lr=.1 if "logits" in name else .02)
                            for name,p in net.named_parameters()])
    x,y = [torch.tensor(np.stack([inputs(root,k)[i] for k in VAL])) for i in (0,1)]
    tic = time.monotonic()
    for step in range(200):
        opt.zero_grad(set_to_none=True)
        z = net(x,tau=.25**(step/199))
        (F.cross_entropy(z.flatten(0,1),y.flatten())*4).backward()
        opt.step()
    return dict(steps=200,elapsed=time.monotonic()-tic,rows=[net.export(j) for j in range(4)])


def zero(v):
    return abs(v)<=EPS


def agreement(pred,actual):
    a,b = zero(pred),zero(actual)
    use = ~(a|b)
    return dict(pred_zero=float(a.mean()),true_zero=float(b.mean()),both_zero=float((a&b).mean()),
                comparable=float(use.mean()),
                agree=float((np.sign(pred[use])==np.sign(actual[use])).mean()) if use.any() else None)


def take(delta):
    idx = delta.argmin(-1)
    mask = delta.min(-1) < -EPS
    return idx,mask


def alternatives(routes):
    table = np.array([[j for j in range(4) if j!=a] for a in range(4)])
    return table[np.asarray(routes,dtype=int)]


def diagnostics(pred,actual):
    a,b = np.triu_indices(3,k=1)
    sign = agreement(pred,actual)
    rank = agreement(pred[...,a]-pred[...,b],actual[...,a]-actual[...,b])
    idx,_ = take(pred)
    winner = np.take_along_axis(actual,idx[...,None],axis=-1)[...,0]
    return dict(sign=sign,rank=rank,improvable=float((actual.min(-1)<-EPS).mean()),
                best=float((winner<=actual.min(-1)+EPS).mean()))


class Evaluator:
    def __init__(self,so,row,x,y):
        self.engine = Static(so,row,x)
        self.y = y
        self.initial = self.engine.src.copy()
        self.sources = np.stack([(np.arange(row["W"])[:,None]+reference.offsets(l,row["W"]))%
                                     row["W"] for l in range(row["L"])])
        logits = self.engine()
        np.testing.assert_allclose(logits,reference.infer(row,x),atol=1e-9,rtol=0.)
        self.base,self.correct = score(logits,y)

    def change(self,l,i,b):
        self.engine.src[l,i] = self.sources[l,i,b]
        loss,correct = score(self.engine(),self.y)
        self.engine.src[l,i] = self.initial[l,i]
        return loss-self.base,correct-self.correct


def evaluate(root,so,row,k):
    start = time.monotonic()
    x,y,ids,_ = inputs(root,k)
    support = Evaluator(so,row,x,y)
    ce,d = gradients(row,x,y)
    assert abs(support.base-ce)<1e-10
    choices = alternatives(row["routes"])
    pred = np.take_along_axis(d,choices,axis=-1)
    actual = np.empty_like(pred)
    for l,i,b in np.ndindex(actual.shape):
        actual[l,i,b] = support.change(l,i,choices[l,i,b])[0]
    diag = diagnostics(pred,actual)
    result = dict(task=k,ids=data.idhash(ids),base=ce,correct=support.correct,
                  pred=pred.tolist(),actual=actual.tolist(),metrics=diag)
    if k in VAL:
        # Both selections are final before using any query data.
        plans = {name:take(delta) for name,delta in (("linear",pred),("exact",actual))}
        xq,yq,qids,_ = inputs(root,k,True)
        val = Evaluator(so,row,xq,yq)
        queries = {}
        for name,(idx,mask) in plans.items():
            changes = []
            for l,i in zip(*np.where(mask)):
                b = choices[l,i,idx[l,i]]
                key = (int(l),int(i),int(b))
                if key not in queries:
                    queries[key] = val.change(*key)
                changes.append([*key,float(actual[l,i,idx[l,i]]),*queries[key]])
            result[name] = changes
        result.update(query_ids=data.idhash(qids),query_loss=val.base,query_correct=val.correct)
    result["seconds"] = time.monotonic()-start
    return result


def save(path,result):
    buf = json.dumps(result,separators=(",",":"),allow_nan=False).encode()
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(buf,mtime=0))
    tmp.replace(path)
    print(path.name,round(result.get("seconds",result.get("elapsed",0)),3),flush=True)


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def run(root,folder,so,out):
    for seed in SEEDS:
        for method in METHODS:
            main = initial(folder,method,seed)
            path = out/f"val-{method}-{seed}.json.gz"
            if not path.exists():
                save(path,fit_validation(root,method,seed,main[0]))
            val = load(path)
            for k,row in zip(MAIN+VAL,main+val["rows"]):
                target = out/f"changes-{method}-{seed}-{k}.json.gz"
                if not target.exists():
                    record = evaluate(root,so,row,k)
                    record.update(method=method,seed=seed)
                    save(target,record)


def per_map(record):
    pred,actual = map(np.asarray,(record["pred"],record["actual"]))
    assert pred.shape==actual.shape==(8,64,3)
    metrics = diagnostics(pred,actual)
    assert metrics==record["metrics"]
    values = {k:metrics[k] for k in ("improvable","best")}
    for k in ("sign","rank"):
        values.update({f"{k}_{n}":v for n,v in metrics[k].items()})
    # Post-hoc descriptive baselines. Ties excluded only for the sign comparison.
    negative = actual < -EPS
    flagged = pred < -EPS
    comparable = ~zero(actual) & ~zero(pred)
    baseline = float((actual[comparable]>EPS).mean())
    values.update(better=float(negative.mean()),worse=float((actual>EPS).mean()),
                  neutral=float(zero(actual).mean()),baseline=baseline,
                  excess=values["sign_agree"]-baseline,
                  recall=float(flagged[negative].mean()),precision=float(negative[flagged].mean()))
    for name in ("linear","exact"):
        if name not in record:
            continue
        changes = np.asarray(record[name])
        assert len(changes) > 0
        values.update({f"{name}_accepted":len(changes)/512,
                       f"{name}_train":float(changes[:,3].mean()),
                       f"{name}_query":float(changes[:,4].mean()),
                       f"{name}_pp":float(changes[:,5].mean()/5),
                       f"{name}_better":float((changes[:,4]<-EPS).mean()),
                       f"{name}_worse":float((changes[:,4]>EPS).mean()),
                       f"{name}_zero":float(zero(changes[:,4]).mean())})
    return values


def summary(out):
    result = {}
    elapsed = steps = 0
    for method in METHODS:
        for seed in SEEDS:
            validation = load(out/f"val-{method}-{seed}.json.gz")
            steps += validation["steps"]
            elapsed += validation["elapsed"]
    result.update(adapt_steps=steps,adapt_seconds=elapsed)
    elapsed = 0
    for method in METHODS:
        for group,tasks in (("main",MAIN),("val",VAL)):
            cubes = {}
            for j,k in enumerate(tasks):
                for s,seed in enumerate(SEEDS):
                    record = load(out/f"changes-{method}-{seed}-{k}.json.gz")
                    assert (record["method"],record["seed"],record["task"]) == (method,seed,k)
                    assert (k in VAL)==("query_loss" in record)
                    elapsed += record["seconds"]
                    for key,v in per_map(record).items():
                        cubes.setdefault(key,np.full((4,5,1),np.nan))[j,s,0] = v
            result[f"{group}_{method}"] = {key:interval(cube) for key,cube in cubes.items()}
    result["evaluation_seconds"] = elapsed
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root")
    p.add_argument("folder",type=Path)
    p.add_argument("so",type=Path)
    p.add_argument("--out",type=Path,default=Path("docs/mosaic3/local-ste"))
    p.add_argument("--summary",action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    if not args.summary:
        run(args.root,args.folder,args.so,args.out)
    summary(args.out)
