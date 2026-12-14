"""Second validation-only rate experiment. Protocol 03251f2."""
import argparse
from base64 import b64encode
import hashlib
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

import data
from entropy_codec import transcode
from episode_val import VALID,eval_batch
from episodes import digest,save,load
from export import pack
from model import Mosaic
from probe import seed_for
from rate_val import SEEDS,REPS,table,entropy


METHODS = ("fl","hl")
TARGETS = (.5,.75)


def target_cost(net,tau,t):
    value = 0.
    for logits in (net.addr_logits,net.route_logits):
        h = entropy(logits,tau)/math.log2(logits.shape[-1])
        value = value + (h-t).abs()
    return value


def fit(root,lib,method,seed,rep,t,anchors):
    x,y,train_hash,ids = eval_batch(root,rep)
    q,yq,val_hash,query = eval_batch(root,None)
    assert not train_hash&val_hash
    net = Mosaic(W=64,L=8,K=16,M=8,T=4,C=5,seed=seed,hier=method=="hl",
        route="learned",library=lib,map_seed=[seed_for("map","cifar",k,seed,rep) for k in VALID])
    start = digest(net.addr_logits,net.route_logits,net.head,net.bias)
    for base,w in zip(anchors,(0.,1.)):
        assert (base["method"],base["seed"],base["rep"],base["weight"],base["steps"])==(
            method,seed,rep,w,200)
        assert (base["start"],base["ids"],base["query"])==(start,ids,query)
    opt = torch.optim.Adam([dict(params=[p],lr=.1 if "logits" in n else .02)
                            for n,p in net.named_parameters()])
    tic = time.monotonic()
    for i in range(200):
        opt.zero_grad(set_to_none=True)
        tau = .25**(i/199)
        z = net(x,tau=tau)
        ce = F.cross_entropy(z.flatten(0,1),y.flatten())*4
        loss = ce+target_cost(net,tau,t).sum()
        loss.backward()
        opt.step()
    elapsed = time.monotonic()-tic
    assert torch.equal(net.bank,lib["bank"]) and (not net.hier or torch.equal(net.defs,lib["defs"]))
    with torch.no_grad():
        hard = net.compile_hard()
        pred = hard(q).argmax(-1)
        train = hard(x).argmax(-1)
    packets = []
    for j,k in enumerate(VALID):
        row = net.export(j)
        row.update(class_ids=list(data.classes(root,"cifar",k)))
        raw = pack([row])
        coded,log = transcode(raw)
        assert transcode(coded,True)[0]==raw
        packets.append(dict(task=k,sha=hashlib.sha256(raw).hexdigest(),data=b64encode(coded).decode(),
                            details=log[0],nm3=len(raw),nm3e=len(coded)))
    return dict(method=method,seed=seed,rep=rep,target=t,start=start,ids=ids,query=query,
                elapsed=elapsed,steps=200,packets=packets,pred=pred.tolist(),
                support_pred=train.tolist(),correct=(pred==yq).sum(1).tolist(),
                support=(train==y).sum(1).tolist(),torch=torch.__version__)


def run(root,folder,base,out):
    for seed in SEEDS:
        for method in METHODS:
            lib,sha = table(folder,method,seed)
            for rep in REPS:
                anchors = [load(base/f"rate-{method}-{seed}-{rep}-{i}.json.gz") for i in (0,3)]
                assert all(r["library"]==sha for r in anchors)
                for t in TARGETS:
                    path = out/f"target-{method}-{seed}-{rep}-{round(t*100)}.json.gz"
                    if not path.exists():
                        result = fit(root,lib,method,seed,rep,t,anchors)
                        result.update(library=sha)
                        save(path,result)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root")
    p.add_argument("libraries",type=Path)
    p.add_argument("--base",type=Path,default=Path("docs/mosaic3/rate-val"))
    p.add_argument("--out",type=Path,default=Path("docs/mosaic3/rate-target"))
    args = p.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    run(args.root,args.libraries,args.base,args.out)
