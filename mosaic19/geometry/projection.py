"""Separate center coverage from transfer to omitted experts, on dev only."""
import argparse
from pathlib import Path
import json
import torch
from .core import statistics, EPS


def energy(g):
    i = torch.arange(len(g),device=g.device)
    return g[i,i,i]


def dense(cal,b):
    i = torch.arange(len(cal),device=cal.device)
    mat = cal[:,b][:,:,b].double()
    rhs = cal[i,i][:,b].double()
    diag = mat.diagonal(dim1=1,dim2=2)
    diag.add_(diag.amax(1)[:,None]*1e-6 + EPS)
    return torch.linalg.solve(mat,rhs.unsqueeze(2)).squeeze(2)


def losses(dev,b,a):
    i = torch.arange(len(dev),device=b.device)
    mat = dev[:,b][:,:,b].double()
    rhs = dev[i,i][:,b].double()
    return (energy(dev) + (a*((mat@a.unsqueeze(2)).squeeze(2)-2*rhs)).sum(1)).clamp_min(0)


def metrics(cal,dev,maps,freq):
    b = maps[1]['centers']
    n,k = len(dev),len(b)
    miss = torch.ones(n,dtype=torch.bool,device=b.device)
    miss[b] = False
    weight = energy(dev).double()
    by_energy = energy(cal).topk(k).indices
    result = dict(coverage=float(weight[b].sum()/weight.sum()),
                  coverage_by_energy=float(weight[by_energy].sum()/weight.sum()),
                  n_omitted_seen=int((miss & (weight>0)).sum()))
    for s,m in maps.items():
        assert torch.equal(b,m['centers'])
        a = weight.new_zeros(n,k).scatter_add_(1,m['ids'],m['coef'].double())
        result[f'S{s}'] = losses(dev,b,a)
    result['dense'] = losses(dev,b,dense(cal,b))
    result['prune'] = weight
    for label,mask in [('all',miss),('rare',miss&(freq<8)),('frequent',miss&(freq>=8))]:
        mass = weight[mask].sum()
        result[label] = {'fraction':float(mass/weight.sum()),'n':int(mask.sum())}
        for name in ('prune','S1','S2','S4','dense'):
            loss = result[name][mask].sum()
            result[label][name] = float((loss/mass).sqrt()) if mass>0 else None
    for name in ('prune','S1','S2','S4','dense'):
        result[name] = float((result[name][miss].sum()/weight.sum()).sqrt())
    return result


@torch.inference_mode()
def main():
    from mosaic19.model19 import load_experts
    parser = argparse.ArgumentParser()
    parser.add_argument('--layer',type=int,required=True)
    args = parser.parse_args()
    tag = f'L{args.layer:02d}'
    w = load_experts('model',args.layer,device='cuda')
    stats = []
    docs = set()
    for split in ('calibration','dev'):
        batch = torch.load(f'data/{tag}_{split}.pt',weights_only=True,map_location='cpu')
        assert docs.isdisjoint(batch['doc'])
        docs.update(batch['doc'])
        x,ids,p = (batch[k].cuda() for k in ('x','ids','p'))
        stats.append(statistics(w,x,ids,p,torch.zeros(len(x),device='cuda',dtype=torch.long)))
    report = {}
    for k in (128,80,64,32):
        maps = {s:torch.load(f'runs/geometry/{tag}_K{k:03d}_S{s}.pt',weights_only=True,
                             map_location='cuda') for s in (1,2,4)}
        report[k] = metrics(stats[0]['gram'],stats[1]['gram'],maps,stats[0]['co'].diag())
    Path(f'summaries/projection_{tag}.json').write_text(json.dumps(report,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    main()
