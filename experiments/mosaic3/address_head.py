"""Pure discrete address heads vs FP32 and fixed readout. Protocol e75d7df."""
import argparse
import gzip
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import data
from head_bits import MODES,budget,pack
from model import Mosaic,Static,select
from probe import images,seed_for
from switches import REPS,SEEDS,TASKS,digest,ids,library


class Readout(nn.Module):
    def __init__(self,lib,seeds,hl,mode,*,depth=4):
        super().__init__()
        self.hl,self.mode = hl,mode
        base = Mosaic(T=len(seeds),L=depth,M=len(lib["defs"]),hier=True,route="learned",library=lib,map_seed=seeds,
                      head=mode!="fixed")
        first = torch.cat((base.head.detach(),base.bias.detach()[:,None]),dim=1)
        if hl:
            del base.head,base.bias
            self.body = base
        if mode=="fp32":
            self.reals = nn.Parameter(first)
        elif mode=="fixed":
            self.register_buffer("fixed",first)
        else:
            if mode not in ("l0","ternary"):
                raise ValueError(mode)
            values = lib["bank"].flatten().clone() if mode=="l0" else torch.tensor([-1.,0.,1.])
            self.register_buffer("values",values/8)
            code = (first[...,None]-self.values).abs().argmin(-1)
            self.register_buffer("start_codes",code)
            self.code_logits = nn.Parameter(.1*F.one_hot(code,len(values)).float())

    def matrix(self,tau=1.,mode="hard"):
        if self.mode=="fixed":
            return self.fixed
        if self.mode=="fp32":
            return self.reals
        if mode=="hard":
            return self.values[self.code_logits.argmax(-1)]
        return select(self.code_logits,tau,mode) @ self.values

    def forward(self,x,tau=1.):
        if self.hl:
            a,b = self.body.matrices(tau,"ste")
            for u,v in zip(a.unbind(1),b.unbind(1)):
                x = x.bmm(u).tanh().bmm(v).tanh()
        m = self.matrix(tau,"ste")
        return x.bmm(m[:,:-1])+m[:,None,-1]

    @torch.no_grad()
    def hard(self,x):
        m = self.matrix()
        if self.hl:
            return Static(*self.body.matrices(),m[:,:-1],m[:,-1])(x)
        return x.bmm(m[:,:-1])+m[:,None,-1]

    @torch.no_grad()
    def rows(self,classes):
        result = []
        for j,labels in enumerate(classes):
            r = dict(classes=labels)
            if self.hl:
                r.update(indices=self.body.addr_logits[j].argmax(-1).numpy(),
                         routes=self.body.route_logits[j].argmax(-1).numpy())
            if self.mode=="fp32":
                r.update(head=self.reals[j].numpy())
            if self.mode in ("l0","ternary"):
                r.update(codes=self.code_logits[j].argmax(-1).numpy())
            result.append(r)
        return result


def fit(root,lib,seed,rep,hl,mode):
    seeds = [seed_for("map","cifar",k,seed,rep) for k in TASKS]
    net = Readout(lib,seeds,hl,mode)
    x,y = images(root,TASKS,20,rep=rep)
    q,labels = images(root,TASKS,split="val")
    classes = [data.classes(root,"cifar",k) for k in TASKS]
    params = list(net.named_parameters())
    start = digest(net.matrix().detach())
    init = digest(net.body.addr_logits.detach(),net.body.route_logits.detach()) if hl else None
    steps = 200 if params else 0
    if steps:
        opt = torch.optim.Adam([dict(params=[p],lr=.02 if n=="reals" else .1) for n,p in params])
    tic = time.monotonic()
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        z = net(x,tau=.25**(step/199))
        loss = F.cross_entropy(z.flatten(0,1),y.flatten())*len(TASKS)
        loss.backward()
        opt.step()
    seconds = time.monotonic()-tic
    with torch.no_grad():
        logits = net.hard(q)
        assert torch.equal(logits,net(q))
        pred = logits.argmax(-1)
        support = net.hard(x).argmax(-1)
        rows = net.rows(classes)
        result = dict(hl=hl,mode=mode,steps=steps,elapsed=seconds,init=init,start=start,
            seed=seed,rep=rep,torch=torch.__version__,params={n:p[0].numel() for n,p in params},
            correct=(pred==labels).sum(1).tolist(),train=(support==y).sum(1).tolist(),
            predictions=pred.tolist(),support=support.tolist(),cost=budget(hl,mode,4))
        if mode in ("l0","ternary"):
            result["changed"] = [int(np.sum(r["codes"]!=net.start_codes[j].numpy()))
                                 for j,r in enumerate(rows)]
    return result,pack(hl,mode,lib["bank"],lib["defs"],rows)


def save(path,buf):
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(buf)
    tmp.replace(path)


def run(root,out,source):
    samples = [ids(root,rep) for rep in REPS]
    for seed in SEEDS:
        table = library(source,seed)
        for rep in REPS:
            base = out/f"heads-{seed}-{rep}.json.gz"
            if base.exists():
                continue
            records = {}
            for hl in (True,False):
                for mode in MODES:
                    name = ("hl_" if hl else "direct_")+mode
                    record,packet = fit(root,table,seed,rep,hl,mode)
                    record.update(packet=digest(np.frombuffer(packet,np.uint8)))
                    save(out/f"{name}-{seed}-{rep}.ah3",packet)
                    records[name] = record
            assert len({r["init"] for r in records.values() if r["hl"]})==1
            for mode in MODES:
                assert records["hl_"+mode]["start"] == records["direct_"+mode]["start"]
            payload = json.dumps(dict(records=records,samples=samples[rep]),separators=(",",":"))
            save(base,gzip.compress(payload.encode(),mtime=0))
            print(seed,rep,round(sum(r["elapsed"] for r in records.values()),3),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("--source",type=Path,default=Path("docs/mosaic3/probe"))
    parser.add_argument("--out",type=Path,default=Path("docs/mosaic3/address-head"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    run(args.root,args.out,args.source)
