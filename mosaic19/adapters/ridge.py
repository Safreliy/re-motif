"""Fit fixed-support links jointly to routed sums, selecting regularization on calibration."""
import argparse
import json
from pathlib import Path

import torch

from .core import cache
from .pilot import sha, tick, peaks


@torch.no_grad()
def moments(bank, z, device):
    c = bank['coef']
    n = c.numel()
    # Normal equations for the delta to c. Last column is teacher.
    gram = torch.zeros(n+1,n+1,device=device,dtype=torch.float64)
    by_doc = {}
    docs = list(map(str,z['doc']))
    for doc in sorted(set(docs)):
        ix = torch.tensor([s==doc for s in docs])
        x,r,p,t = [z[k][ix].to(device) for k in ('x','ids','p','y')]
        y,_ = cache(bank,x,r)
        u = (y.float()*p[...,None,None]).flatten(1,2)
        v = (t.float()*p[...,None]).sum(1)
        mat = torch.cat((u,v[:,None]),1)
        idx = (r[...,None]*c.size(1)+torch.arange(c.size(1),device=device)).flatten(1)
        idx = torch.cat((idx,idx.new_full((len(idx),1),n)),1)
        pairs = idx[:,:,None]*(n+1)+idx[:,None,:]
        g = torch.zeros_like(gram)
        g.view(-1).index_add_(0,pairs.flatten(),(mat@mat.transpose(1,2)).flatten().double())
        by_doc[doc]=g
        gram+=g
    return gram,by_doc


def fit(g, prior, lam):
    h = g[:-1,:-1]
    d = g[:-1,-1]-h@prior
    unit = h.diagonal().mean()
    return prior+torch.linalg.solve(h+torch.eye(len(d),device=d.device,dtype=d.dtype)*(unit*lam),d)


def nmse(g,c):
    v = torch.cat((c,c.new_tensor([-1.])))
    return float((v@g@v)/g[-1,-1])


def main():
    a = argparse.ArgumentParser()
    a.add_argument('bank',type=Path)
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--layer',type=int,default=0)
    args = a.parse_args()
    start = tick(torch.device('cuda'))
    b = torch.load(args.bank,map_location='cpu',weights_only=True)
    bank = {k:b[k].cuda() for k in ('gate','up','down','coef','ids')}
    prior = bank['coef'].flatten().double()
    docs = set()
    inputs = {}
    def read(split):
        path = Path(f'data/L{args.layer:02}_{split}.pt')
        z = torch.load(path,map_location='cpu',weights_only=True)
        keys = set(map(str,z['doc']))
        assert z['layer']==args.layer and not keys.intersection(docs)
        docs.update(keys)
        inputs[split]=sha(path)
        return moments(bank,z,prior.device)
    train,_ = read('train')
    cal,_ = read('calibration')
    choices = {'prior':prior}
    for power in range(-5,6):
        choices[str(power)] = fit(train,prior,10.**power).float().double()
    losses = {k:[nmse(train,c),nmse(cal,c)] for k,c in choices.items()}
    key = min(losses,key=lambda k:losses[k][1])
    dev,by_doc = read('dev')
    sel = choices[key]
    result = dict(bank=sha(args.bank),inputs=inputs,train_cal_nmse=losses,selected=key,
                  delta_norm=float((sel-prior).norm()),dev_nmse=[nmse(dev,c) for c in (prior,sel)],
                  dev_doc={k:[nmse(g,prior),nmse(g,sel),float(g[-1,-1])] for k,g in by_doc.items()},
                  seconds=tick(prior.device)-start,**peaks(prior.device))
    with args.out.open('x',encoding='utf8') as f:
        json.dump(result,f,allow_nan=False,indent=2)


if __name__=='__main__':
    main()
