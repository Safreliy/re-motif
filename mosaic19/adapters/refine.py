"""Same initial bank, batches, objective and final evaluation as D00, unfreezing G/U/D."""
import json
from pathlib import Path

import torch
from torch.nn.functional import silu
from .pilot import Adapter,cache,errors,score,sha,tick,peaks,ratios


def forward(bank,x,r):
    route = bank['ids'][r]
    k = len(bank['gate'])
    # Compute the same component once per token, letting autograd sum all paths.
    key = route.flatten(1)+k*torch.arange(len(x),device=x.device)[:,None]
    active,inverse = key.unique(return_inverse=True)
    ids = active%k
    token = active//k
    counts = ids.bincount(minlength=k)
    slot = ids.argsort().argsort()-(counts.cumsum(0)-counts)[ids]
    packed = x.new_zeros(k,int(counts.max()),x.size(-1))
    packed[ids,slot] = x[token]
    def mm(a,name):
        return torch.bmm(a,bank[name].to(x.dtype).transpose(1,2))
    mid = silu(mm(packed,'gate'))*mm(packed,'up')
    y = mm(mid,'down')[ids,slot][inverse].view(*route.shape,-1)
    return (y.float()*bank['coef'][r][...,None]).sum(2)


def main():
    src = Path('runs/bank/L00_K064_S2_R0.pt')
    paths = [Path(f'data/L00_{s}.pt') for s in ('train','dev')]
    digest = {str(p):sha(p) for p in [src,*paths]}
    records = []
    device = torch.device('cuda')
    for p in paths:
        z = torch.load(p,map_location='cpu',weights_only=True)
        records.append((*[z[k].cuda() for k in ('x','ids','y','p')],list(map(str,z['doc']))))
    train,(x,r,t,p,doc) = records
    assert not set(doc).intersection(train[-1])
    for seed in [1901,1902,1903]:
        file = Path('summaries')/('D00.jsonl' if seed==1901 else f'D00_{seed}.jsonl')
        meta,_,base,_,static,*_ = map(json.loads,file.read_text().splitlines())
        assert meta['sha']==digest and meta['options']['steps']==160 and meta['options']['seed']==seed
        raw = torch.load(src,map_location='cpu',weights_only=True)
        bank = {k:torch.nn.Parameter(raw[k].float().cuda()) for k in ('gate','up','down','coef')}
        bank['ids'] = raw['ids'].cuda()
        params = [bank[k] for k in ('gate','up','down','coef')]
        count = sum(v.numel() for v in params)
        torch.cuda.reset_peak_memory_stats()
        start = tick(device)
        opt = torch.optim.Adam([dict(params=params[:3],lr=.0001),dict(params=params[3:],lr=.01)],foreach=False)
        gen = torch.Generator().manual_seed(seed)
        history = []
        for i in range(160):
            idx = torch.randint(len(train[0]),(64,),generator=gen).cuda()
            a,b,y,w = [v[idx] for v in train[:-1]]
            opt.zero_grad(set_to_none=True)
            pred = forward(bank,a,b)
            e = errors(pred,y,w).sum(0)
            loss = (e[:2]/e[2:].clamp_min(1e-20)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.)
            opt.step()
            if i in (0,80,159):
                history.append([i,loss.item()])
        elapsed = tick(device)-start
        with torch.no_grad():
            stored = {k:v.detach().bfloat16() if k in ('gate','up','down') else v.detach()
                      for k,v in bank.items()}
            docs,total = score(Adapter(stored,'fixed',0),(x,r,*cache(stored,x,r),t,p,doc))
            result = dict(seed=seed,sha=digest,trainable=count,fit_s=elapsed,train_loss=history,
                          bytes=sum(v.nbytes for v in stored.values()),dev_doc=docs,
                          dev_relative_l2=ratios(total.sum(0)).tolist(),
                          static_initial_loss=static['train_loss'][0][1],
                          fixed=base['dev_relative_l2'],**peaks(device))
            with Path(f'summaries/Drefine_{seed}.json').open('x',encoding='utf8') as f:
                json.dump(result,f,allow_nan=False,indent=2)
            print(seed,result['dev_relative_l2'],flush=True)
        del opt,bank,params,stored,pred,loss,e


if __name__=='__main__':
    main()
