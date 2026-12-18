"""Two-stage graph search. Only train summaries leave the catalogue builder."""
import argparse
import json
from pathlib import Path

import torch

from .core import cache
from .pilot import sha


def load_domain(root, layer, split, domain, device):
    ids = {str(d['id']) for d in map(json.loads,(root/f'{split}.jsonl').read_text(
        encoding='utf8').splitlines()) if d['domain']==domain}
    data = torch.load(root/f'L{layer:02}_{split}.pt',map_location='cpu',weights_only=True)
    pick = torch.tensor([str(i) in ids for i in data['doc']])
    if not pick.any() or data['layer']!=layer:
        raise ValueError('domain missing or wrong layer')
    return tuple(data[k][pick].to(device) for k in ('x','ids','p','y'))


def decompose(bank,data,groups):
    x,r,p,t = data
    y,_ = cache(bank,x,r)
    c = bank['coef'][r]
    top = c.abs().argmax(2,keepdim=True)
    parts = y.float()*(c*p[...,None])[...,None]
    primary = parts.gather(2,top[...,None].expand(-1,-1,1,x.shape[-1])).squeeze(2)
    secondary = parts.sum(2)-primary
    truth = (t.float()*p[...,None]).sum(1)
    residual = truth-primary.sum(1)
    deltas = torch.stack([(secondary*(groups[r]==i)[...,None]).sum(1) for i in range(8)])
    return residual,deltas,truth.square().sum()


def catalogue(bank,data):
    route = data[1]
    n = len(bank['coef'])
    assert bank['coef'].shape==(n,2) and n%8==0
    count = route.flatten().bincount(minlength=n)
    groups = count.argsort(stable=True).argsort()//(n//8)
    res,d,t = decompose(bank,data,groups)
    gain = (res.square().sum()-(res-d).square().sum((1,2)))/t
    overlap = d.flatten(1)@d.flatten(1).T/t
    return groups,dict(routes=[int(count[groups==i].sum()) for i in range(8)],
                       gain=gain.tolist(),overlap=overlap.tolist(),base=float(res.square().sum()/t))


def compare(cat, proposals, data):
    if len(set(proposals))!=8 or any(len(s)!=4 or len(set(s))!=4 or
        s!=''.join(sorted(s)) or not set(s)<=set('01234567') for s in proposals):
        raise ValueError('need eight distinct sorted 4-of-8 proposals')
    res,d,t = data
    def evaluate(s):
        return float(((res-d[list(map(int,s))].sum(0)).square().sum()/t).sqrt())
    def key(g):
        return ''.join(map(str,sorted(g)))
    selected = set()
    rest = set(range(8))
    def marginal(i):
        return cat['gain'][i]-2*sum(cat['overlap'][i][j] for j in selected)
    for _ in range(4):
        i = max(sorted(rest),key=marginal)
        rest.remove(i)
        selected.add(i)
    def expected(g):
        return sum(cat['gain'][i]-sum(cat['overlap'][i][j] for j in g if j!=i) for i in g)
    swaps = [selected-{i}|{j} for i in sorted(selected) for j in sorted(rest)]
    greedy = [key(selected)]+[key(s) for s in sorted(swaps,key=expected,reverse=True)[:7]]
    return {name:{s:evaluate(s) for s in candidates} for name,candidates in
            [('astra',proposals),('greedy',greedy)]}


def main():
    a = argparse.ArgumentParser()
    a.add_argument('bank',type=Path)
    a.add_argument('--root',type=Path,default=Path('data'))
    a.add_argument('--domain',default='python')
    a.add_argument('--layer',type=int,default=0)
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--proposals',nargs=8)
    args = a.parse_args()
    b = torch.load(args.bank,map_location='cpu',weights_only=True)
    bank = {k:b[k].cuda() for k in ('gate','up','down','coef','ids')}
    def load(split):
        return load_domain(args.root,args.layer,split,args.domain,'cuda')
    groups,cat = catalogue(bank,load('train'))
    result = dict(bank=sha(args.bank),domain=args.domain,layer=args.layer,train=cat)
    if args.proposals:
        result['dev'] = compare(cat,args.proposals,decompose(bank,load('dev'),groups))
    with args.out.open('x',encoding='utf8') as f:
        json.dump(result,f,allow_nan=False,indent=2)


if __name__=='__main__':
    main()
