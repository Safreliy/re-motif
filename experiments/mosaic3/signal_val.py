"""Paired validation depth and residual readout controls. Protocol 18a8afc."""
import argparse
from base64 import b64encode
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

import data
from address_head import Readout
from address_val import REPS, SEEDS
from episode_val import VALID, eval_batch
from episodes import digest, load, save
from export import MAGIC, pack, unpack
from probe import seed_for
from rate_val import table


MIX = b"MX3\x01"
DEPTHS = {"mix":8, "d1":1, "d2":2, "d4":4}


def bits(depth,n):
    return (1408 if depth else 256) + n*(10440+320*depth)


def packet(net,lib,labels,mix):
    rows = []
    for r in net.rows(labels):
        rows.append(dict(W=64,L=net.body.L,C=5,K=16,M=8,hier=True,free=False,train_head=True,
            route="learned",bank=lib["bank"].numpy(),defs=lib["defs"].numpy(),
            class_ids=r["classes"],head=r["head"][:-1],bias=r["head"][-1],
            indices=r["indices"],routes=r["routes"]))
    blob = pack(rows)
    assert len(blob)*8==bits(net.body.L,len(rows))
    return MIX+blob[4:] if mix else blob


def restore(blob):
    mix = blob[:4]==MIX
    rows = unpack(MAGIC+blob[4:] if mix else blob)
    if mix and any(r["L"]!=8 for r in rows):
        raise ValueError("MX3 requires eight stages")
    return rows,mix


def start(lib,seed,rep,depth):
    seeds = [seed_for("map","cifar",k,seed,rep) for k in VALID]
    full = Readout(lib,seeds,True,"fp32",depth=8)
    prefix = Readout(lib,seeds,True,"fp32",depth=depth)
    with torch.no_grad():
        for key in ("addr_logits","route_logits"):
            getattr(prefix.body,key).copy_(getattr(full.body,key)[:,:depth])
    assert torch.equal(prefix.reals,full.reals)
    return prefix,digest(full.body.addr_logits,full.body.route_logits)


def forward(net,x,mix,tau=1.,mode="ste"):
    a,b = net.body.matrices(tau,mode)
    h = x
    for u,v in zip(a.unbind(1),b.unbind(1)):
        h = h.bmm(u).tanh().bmm(v).tanh()
    if mix:
        h = (x+h)/math.sqrt(2.)
    return h.bmm(net.reals[:,:-1])+net.reals[:,None,-1]


def fit(root,lib,anchor,name):
    seed,rep = anchor["seed"],anchor["rep"]
    x,y,pixels,ids = eval_batch(root,rep)
    q,yq,query_pixels,query = eval_batch(root,None)
    assert not pixels&query_pixels and (ids,query)==(anchor["ids"],anchor["query"])
    net,init = start(lib,seed,rep,DEPTHS[name])
    head = digest(net.reals)
    assert init==anchor["runs"]["hl_fp32"]["init"]
    assert head==anchor["runs"]["hl_fp32"]["start"]==anchor["runs"]["direct_fp32"]["start"]
    prefix = digest(net.body.addr_logits,net.body.route_logits)
    mix = name=="mix"
    opt = torch.optim.Adam([dict(params=[p],lr=.02 if n=="reals" else .1)
                            for n,p in net.named_parameters()])
    tic = time.monotonic()
    for i in range(200):
        opt.zero_grad(set_to_none=True)
        z = forward(net,x,mix,.25**(i/199))
        (F.cross_entropy(z.flatten(0,1),y.flatten())*4).backward()
        opt.step()
    elapsed = time.monotonic()-tic
    with torch.no_grad():
        pred = forward(net,q,mix,mode="hard").argmax(-1)
        train = forward(net,x,mix,mode="hard").argmax(-1)
        assert torch.equal(pred,forward(net,q,mix).argmax(-1))
        assert torch.equal(lib["bank"],net.body.bank) and torch.equal(lib["defs"],net.body.defs)
        payload = packet(net,lib,[data.classes(root,"cifar",k) for k in VALID],mix)
    return dict(seed=seed,rep=rep,name=name,steps=200,elapsed=elapsed,ids=ids,query=query,
        start=head,init=init,prefix=prefix,library=anchor["library"],packet=b64encode(payload).decode(),
        pred=pred.tolist(),support_pred=train.tolist(),correct=(pred==yq).sum(1).tolist(),
        support=(train==y).sum(1).tolist(),torch=torch.__version__)


def run(root,folder,base,out):
    for name in DEPTHS:
        for seed in SEEDS:
            lib,sha = table(folder,"hl",seed)
            for rep in REPS:
                anchor = load(base/f"heads-{seed}-{rep}.json.gz")
                assert (anchor["seed"],anchor["rep"],anchor["library"])==(seed,rep,sha)
                path = out/f"signal-{name}-{seed}-{rep}.json.gz"
                if not path.exists():
                    save(path,fit(root,lib,anchor,name))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root")
    p.add_argument("libraries",type=Path)
    p.add_argument("--base",type=Path,default=Path("docs/mosaic3/address-val"))
    p.add_argument("--out",type=Path,default=Path("docs/mosaic3/signal-val"))
    args = p.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    run(args.root,args.libraries,args.base,args.out)
