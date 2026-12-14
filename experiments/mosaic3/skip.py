"""Couple two-bit source selection to delayed states. Source-only protocol 224a7bc."""
import argparse
import gzip
import json
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from model import Mosaic,select
from probe import images,seed_for
from switches import SEEDS,REPS,TASKS,digest,ids,library


def execute(x,first,second,head,bias,skip):
    history = [x]
    for a,b in zip(first,second):
        features = torch.cat(history,dim=-1) if len(history)>1 else history[0]
        x = features.bmm(a[:,:features.size(-1)]).tanh().bmm(b).tanh()
        history.insert(0,x)
        del history[3 if skip else 1:]
    return x.bmm(head)+bias[:,None]


class DelayStatic(nn.Module):
    """A hard graph using at most two extra states. No learned coefficients for routes."""
    def __init__(self,a,b,head,bias):
        super().__init__()
        self.register_buffer("head",head.detach().clone())
        self.register_buffer("bias",bias.detach().clone())
        self.register_buffer("b",b.detach().clone())
        for l,u in enumerate(a.unbind(1)):
            used = head.shape[1]*min(l+1,3)
            self.register_buffer(f"a{l}",u[:,:used].detach().clone())

    def forward(self,x):
        first = (getattr(self,f"a{l}") for l in range(self.b.shape[1]))
        return execute(x,first,self.b.unbind(1),self.head,self.bias,True)


class Delay(Mosaic):
    def __init__(self,skip,**kwargs):
        super().__init__(**kwargs)
        self.skip = skip
        delay = torch.tensor([0,0,0,1,2])[None,None,:]
        depth = torch.arange(self.L)[:,None,None]
        self.register_buffer("delayed",self.sources+torch.minimum(depth,delay)*self.W)

    def matrices(self,tau=1.,selection="hard"):
        if not self.skip:
            return super().matrices(tau,selection)
        t,l,w = self.T,self.L,self.W
        u,v = self.decode(tau,selection).unbind(3)
        if self.route=="learned" and selection!="hard":
            p = select(self.route_logits,tau,selection)
            coeff = torch.cat([u[...,:1],u[...,1:]*p.unsqueeze(-2)],-1)
            src = self.delayed.expand(t,-1,-1,-1)
        else:
            rid = self.route_logits.argmax(-1)
            second = self.delayed[...,1:].expand(t,-1,-1,-1).gather(-1,rid[...,None])
            src = torch.cat([self.delayed[...,:1].expand(t,-1,-1,-1),second],-1)
            coeff = u
        idx = src.unsqueeze(-2).expand_as(coeff)
        a = u.new_zeros(t,l,2*w,3*w).scatter_(-1,idx.reshape(t,l,2*w,-1),coeff.reshape(t,l,2*w,-1))
        dst = self.targets[None,:,:,None,:].expand_as(v)
        b = v.new_zeros(t,l,2*w,w).scatter_(-1,dst.reshape(t,l,2*w,2),
                                        (v.transpose(-1,-2)/2**.5).reshape(t,l,2*w,2))
        return a.transpose(-1,-2),b

    def forward(self,x,tau=1.,selection="ste"):
        a,b = self.matrices(tau,selection)
        return execute(x,a.unbind(1),b.unbind(1),self.head,self.bias,self.skip)

    @torch.no_grad()
    def compile_hard(self):
        if not self.skip:
            return super().compile_hard()
        return DelayStatic(*self.matrices(),self.head,self.bias)


def fit(root,lib,seed,rep,cell):
    skip = cell in ("C","D")
    route = "learned" if cell in ("B","D") else "random"
    net = Delay(skip,hier=True,route=route,library=lib,T=4,
        map_seed=[seed_for("map","cifar",k,seed,rep) for k in TASKS])
    start = digest(*(p.detach() for p in (net.addr_logits,net.route_logits,net.head,net.bias)))
    x,y = images(root,TASKS,20,rep=rep)
    q,yq = images(root,TASKS,split="val")
    opt = torch.optim.Adam([dict(params=[p],lr=.1 if "logits" in n else .02)
                            for n,p in net.named_parameters()])
    tic = time.monotonic()
    for i in range(200):
        opt.zero_grad(set_to_none=True)
        z = net(x,tau=.25**(i/199))
        (F.cross_entropy(z.flatten(0,1),y.flatten())*4).backward()
        opt.step()
    elapsed = time.monotonic()-tic
    with torch.no_grad():
        hard = net.compile_hard()
        payload = sum(p.numel()*p.element_size() for p in hard.buffers())
        logits = hard(q)
        torch.testing.assert_close(logits,net(q),atol=1e-5,rtol=0.)
        pred = logits.argmax(-1)
        support = hard(x).argmax(-1)
        rows = [{k:v for k,v in net.export(j).items() if k in (
            "indices","head","bias","routes","initial_routes")} for j in range(4)]
        net.skip = not skip
        other = net.compile_hard()(q).argmax(-1)
    return dict(cell=cell,seed=seed,rep=rep,start=start,steps=200,elapsed=elapsed,
        pred=pred.tolist(),support_pred=support.tolist(),flipped_pred=other.tolist(),
        correct=(pred==yq).sum(1).tolist(),support=(support==y).sum(1).tolist(),
        flipped=(other==yq).sum(1).tolist(),maps=rows,decoded_bytes=payload//4)


def run(root,out,source):
    samples = [ids(root,r) for r in REPS]
    for seed in SEEDS:
        table = library(source,seed)
        for rep in REPS:
            path = out/f"skip-{seed}-{rep}.json.gz"
            if path.exists():
                continue
            runs = {cell:fit(root,table,seed,rep,cell) for cell in "ABCD"}
            assert len({r["start"] for r in runs.values()})==1
            record = dict(samples=samples[rep],bank=digest(table["bank"],table["defs"]),
                          torch=torch.__version__,runs=runs)
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(gzip.compress(json.dumps(record,separators=(",",":")).encode(),mtime=0))
            tmp.replace(path)
            print(path.name,round(sum(r["elapsed"] for r in runs.values()),3),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root")
    p.add_argument("--out",type=Path,default=Path("docs/mosaic3/skip"))
    p.add_argument("--source",type=Path,default=Path("docs/mosaic3/probe"))
    args = p.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    run(args.root,args.out,args.source)
