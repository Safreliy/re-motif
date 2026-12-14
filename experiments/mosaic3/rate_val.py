"""Paired validation-only marginal address coding sweep. Protocol 7d3de6c."""
import argparse
from base64 import b64encode
import hashlib
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F

import data
from entropy_codec import transcode
from episode_val import VALID,eval_batch
from episodes import digest,save,load
from export import pack
from model import Mosaic,select
from probe import seed_for

METHODS = ("ff","fl","hf","hl")
SEEDS = range(200,205)
REPS = range(3)
WEIGHTS = (0.,.01,.1,1.)


def entropy(logits,tau):
    """STE for aggregate symbol counts in each independent packet."""
    t,k = logits.shape[0],logits.shape[-1]
    p = select(logits,tau,"ste").reshape(t,-1,k)
    q = (p.sum(1)+.5)/(p.shape[1]+.5*k)
    return -(q*q.log2()).sum(1)


def rate(net,tau):
    result = (1 if net.hier else 4)*entropy(net.addr_logits,tau)
    if net.route=="learned":
        result = result + entropy(net.route_logits,tau)
    return result


def table(folder,method,seed):
    path = folder/f"main_cifar_{method}_{seed}.json"
    blob = path.read_bytes()
    src = json.loads(blob)
    lib = {"bank":torch.tensor(src["bank"])}
    if method[0]=="h":
        lib["defs"] = torch.tensor(src["defs"],dtype=torch.long)
    return lib,hashlib.sha256(blob).hexdigest()


def fit(root,lib,method,seed,rep,weight):
    x,y,train_hash,ids = eval_batch(root,rep)
    q,yq,val_hash,query = eval_batch(root,None)
    assert not train_hash&val_hash
    net = Mosaic(W=64,L=8,K=16,M=8,T=4,C=5,seed=seed,hier=method[0]=="h",
        route="learned" if method[1]=="l" else "fixed",library=lib,
        map_seed=[seed_for("map","cifar",k,seed,rep) for k in VALID])
    start = digest(net.addr_logits,net.route_logits,net.head,net.bias)
    opt = torch.optim.Adam([dict(params=[p],lr=.1 if "logits" in n else .02)
                            for n,p in net.named_parameters()])
    trace = []
    tic = time.monotonic()
    for i in range(200):
        tau = .25**(i/199)
        opt.zero_grad(set_to_none=True)
        z = net(x,tau=tau)
        ce = F.cross_entropy(z.flatten(0,1),y.flatten())*4
        loss = ce + weight*rate(net,tau).sum() if weight else ce
        loss.backward()
        if i in (0,9,49,99,199):
            with torch.no_grad():
                trace.append(dict(step=i+1,ce=float(ce/4),rate=rate(net,tau).tolist()))
        opt.step()
    elapsed = time.monotonic()-tic
    assert torch.equal(net.bank,lib["bank"])
    assert not net.hier or torch.equal(net.defs,lib["defs"])
    with torch.no_grad():
        hard = net.compile_hard()
        pred = hard(q).argmax(-1)
        fit_pred = hard(x).argmax(-1)
    packets = []
    for j,k in enumerate(VALID):
        row = net.export(j)
        row["class_ids"] = list(data.classes(root,"cifar",k))
        raw = pack([row])
        coded,log = transcode(raw)
        recovered,_ = transcode(coded,True)
        assert recovered==raw
        packets.append(dict(task=k,sha=hashlib.sha256(raw).hexdigest(),data=b64encode(coded).decode(),
                            details=log[0],nm3=len(raw),nm3e=len(coded)))
    return dict(method=method,seed=seed,rep=rep,weight=weight,start=start,ids=ids,query=query,
                elapsed=elapsed,steps=200,trace=trace,packets=packets,pred=pred.tolist(),
                support_pred=fit_pred.tolist(),correct=(pred==yq).sum(1).tolist(),
                support=(fit_pred==y).sum(1).tolist(),torch=torch.__version__)


def run(root,folder,out):
    for seed in SEEDS:
        for method in METHODS:
            lib,sha = table(folder,method,seed)
            for rep in REPS:
                starts = set()
                for i,weight in enumerate(WEIGHTS):
                    path = out/f"rate-{method}-{seed}-{rep}-{i}.json.gz"
                    if path.exists():
                        row = load(path)
                        assert (row["method"],row["seed"],row["rep"],row["weight"],row["library"]) == (
                            method,seed,rep,weight,sha)
                    else:
                        row = fit(root,lib,method,seed,rep,weight)
                        row.update(library=sha)
                        save(path,row)
                    starts.add(row["start"])
                assert len(starts)==1


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root")
    p.add_argument("libraries",type=Path)
    p.add_argument("--out",type=Path,default=Path("docs/mosaic3/rate-val"))
    args = p.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    run(args.root,args.libraries,args.out)
