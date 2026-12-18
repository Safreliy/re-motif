import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from .core import Adapter, cache, errors


def sha(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def tick(device):
    if device.type=='cuda':
        torch.cuda.synchronize()
    return time.perf_counter()


def peaks(device):
    if device.type=='cuda':
        return dict(allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())
    return {}


def ratios(sums):
    return (sums[..., :2]/sums[..., 2:].clamp_min(1e-30)).sqrt()


def score(model, data):
    x,r,y,h,t,p,doc = data
    with torch.no_grad():
        e = torch.cat([errors(model(a,b,c,d),f,g) for a,b,c,d,f,g in
                       zip(*(v.split(64) for v in data[:-1]))]).double().cpu()
    u = sorted(set(doc))
    total = torch.stack([e[[s==k for s in doc]].sum(0) for k in u])
    if not total.isfinite().all() or (total[:,2:]<=0).any():
        raise ValueError('invalid energies')
    return dict(zip(u,total.tolist())),total


@torch.no_grad()
def greedy(bank, data):
    # Best single candidate within the supplied support. Unseen experts retain prior.
    _,r,y,_,t,_,_ = data
    c = bank['coef']
    num,den = torch.zeros_like(c),torch.zeros_like(c)
    for a,b,i in zip(y.split(64),t.split(64),r.split(64)):
        num.index_add_(0,i.flatten(),(a.float()*b.float().unsqueeze(2)).sum(-1).flatten(0,1))
        den.index_add_(0,i.flatten(),a.float().square().sum(-1).flatten(0,1))
    den = den.clamp_min(1e-20)
    best = (num.square()/den).argmax(1,keepdim=True)
    single = torch.zeros_like(c).scatter_(1,best,(num/den).gather(1,best))
    return torch.where(num.abs().sum(1,keepdim=True)>0,single,c)


def run(bank, raw, seed, steps, budgets, layers):
    dev = bank['gate'].device
    frozen = sum(bank[k].nbytes for k in ('gate','up','down','ids'))
    def prepare(b):
        return [(x,r,*cache(b,x,r),t,p,doc) for x,r,t,p,doc in raw]
    start = tick(dev)
    train,val = prepare(bank)
    yield dict(mode='cache',seconds=tick(dev)-start,**peaks(dev))
    base = None
    specs = [('fixed',0),('greedy',0),('static',0)]
    specs += [(m,b) for b in budgets for m in ('dynamic','lora','adapter')]
    specs += [('random',0),('random_static',0)]
    for method,budget in specs:
        if dev.type=='cuda':
            torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(seed)
        start = tick(dev)
        b = bank
        if method=='random':
            # Preserve component usage histogram over the catalogue of experts.
            order = torch.randperm(len(bank['ids']),device=dev)
            b = dict(bank,ids=bank['ids'][order],coef=bank['coef'][order])
            del train,val
            train,val = prepare(b)
        elif method=='random_static':
            b = random_bank
        elif method=='greedy':
            b = dict(bank,coef=greedy(bank,train))
        if method=='random':
            random_bank = b
        mode = dict(greedy='fixed',random='fixed',random_static='static').get(method,method)
        model = Adapter(b,mode,budget/layers)
        count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        storage = frozen+sum(p.nbytes for p in model.parameters())
        history = []
        if count:
            params = [dict(params=[model.c],lr=.01)]
            if model.rank:
                params.append(dict(params=[model.a,model.b],lr=.001))
            opt = torch.optim.Adam(params,foreach=False)
            gen = torch.Generator().manual_seed(seed)
            for i in range(steps):
                idx = torch.randint(len(train[0]),(64,),generator=gen).to(dev)
                x,r,y,h,t,p = [z[idx] for z in train[:-1]]
                opt.zero_grad(set_to_none=True)
                v = errors(model(x,r,y,h),t,p).sum(0)
                loss = (v[:2]/v[2:].clamp_min(1e-20)).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
                if i in (0,steps//2,steps-1):
                    history.append((i,loss.item()))
            del opt,params,x,r,y,h,t,p,v,loss
        elapsed = tick(dev)-start
        docs,total = score(model,val)
        if base is None:
            base = total
        ix = torch.randint(len(total),(2000,len(total)),generator=torch.Generator().manual_seed(1919))
        diff = ratios(total[ix].sum(1))-ratios(base[ix].sum(1))
        ci = diff.quantile(torch.tensor([.025,.975],dtype=torch.double),dim=0)
        yield dict(mode=method,target=budget,rank=model.rank,trainable=count,
                   projected=count*layers,bytes=storage,fit_s=elapsed,dev_s=tick(dev)-start-elapsed,
                   dev_relative_l2=ratios(total.sum(0)).tolist(),delta_ci=ci.tolist(),
                   train_loss=history,dev_doc=docs,**peaks(dev))
        del model


def main():
    a = argparse.ArgumentParser()
    a.add_argument('bank',type=Path)
    a.add_argument('--layer',type=int,default=0)
    a.add_argument('--seed',type=int,default=1901)
    a.add_argument('--steps',type=int,default=160)
    a.add_argument('--layers',type=int,default=40)
    a.add_argument('--budgets',type=int,nargs='+',default=[1000000,4000000,16000000])
    a.add_argument('--out',type=Path,required=True)
    args = a.parse_args()
    paths = [Path(f'data/L{args.layer:02}_{s}.pt') for s in ('train','dev')]
    bank = torch.load(args.bank,map_location='cpu',weights_only=True)
    if any(k in bank and bank[k] is not None and bank[k].numel() for k in ('left','right')):
        raise ValueError('R0 only')
    bank = {k:bank[k].detach().cuda() for k in ('gate','up','down','ids','coef')}
    raw = []
    for path in paths:
        z = torch.load(path,map_location='cpu',weights_only=True)
        if z['layer']!=args.layer or len(z['x'])>8192:
            raise ValueError('pilot layer or size')
        raw.append((*[z[k].cuda() for k in ('x','ids','y','p')],list(map(str,z['doc']))))
    if set(raw[0][-1]) & set(raw[1][-1]):
        raise ValueError('document overlap')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x',encoding='utf8') as f:
        meta = dict(options=vars(args),torch=torch.__version__,gpu=torch.cuda.get_device_name(),
                    sha={str(p):sha(p) for p in [args.bank,*paths]},tokens=[len(t[0]) for t in raw])
        print(json.dumps(meta,default=str),file=f,flush=True)
        for row in run(bank,raw,args.seed,args.steps,args.budgets,args.layers):
            print(json.dumps(row,allow_nan=False),file=f,flush=True)
            print(row['mode'],row.get('dev_relative_l2'),flush=True)


if __name__=='__main__':
    main()
