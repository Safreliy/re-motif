import argparse
import csv
import json
import math
import time
from pathlib import Path
import torch
from .core import EPS, aligned, centers, error, fit, sparse, statistics, weight_cos


def pairs(w,cal,dev,seed,path):
    c,score = fit(cal)
    wc = weight_cos(w)
    e = len(wc)
    i = torch.arange(e,device=wc.device)
    valid = cal['co'].diag() >= 8
    available = valid[:,None] & valid[None,:] & (i[:,None]!=i)
    rand = torch.rand((e,e),generator=torch.Generator().manual_seed(seed)).to(i.device)
    doc_power,doc_cross = dev['docs'].unbind(1)
    residual = (doc_power-2*c*doc_cross+c.square()*doc_power.mT).clamp_min(0)
    n = len(doc_power)
    bootstrap = torch.randint(n,(1000,n),generator=torch.Generator().manual_seed(seed)).to(i.device)
    result, rows = {}, []
    for method,s in [('functional',score),('weight',wc),('random',rand)]:
        j = s.masked_fill(~available,-torch.inf).argmax(1)
        selected = available.any(1) & (dev['power'][i,j]>0)
        t = i[selected]
        b = j[selected]
        if not len(t):
            continue
        num,den = residual[:,t,b],doc_power[:,t,b]
        rel = (num.sum(0)/den.sum(0)).sqrt()
        ratio = (num.sum()/den.sum()).sqrt()
        interval = (num.sum(1)[bootstrap].sum(1)/den.sum(1)[bootstrap].sum(1).clamp_min(EPS)).sqrt()
        result[method] = dict(n=len(t),median=rel.median().item(),pooled=ratio.item(),
            ci95=torch.quantile(interval,interval.new_tensor([.025,.975])).tolist(),
            p95=torch.quantile(rel,.95).item())
        for cut in (.1,.25,.5,.75,.9):
            picked = (1-score[t,b]).sqrt()<=cut
            result[method][str(cut)] = [int(picked.sum()),int((picked & (rel<=cut)).sum())]
        for a,z,r in zip(t.tolist(),b.tolist(),rel.tolist()):
            rows.append(dict(method=method,i=a,j=z,n_i=int(cal['co'][a,a]),n_j=int(cal['co'][z,z]),
                co=int(cal['co'][a,z]),dev_union=int(dev['union'][a,z]),
                gate_near=float(cal['near'][a]),raw_cos=float(wc[a,z]),
                aligned_deg=math.degrees(math.acos(min(1.,aligned(w,a,z)))),
                c=float(c[a,z]),cal_rel=float((1-score[a,z]).sqrt()),dev_rel=r,
                amplitude_ratio=float((cal['power'][a,z]/cal['power'][z,a].clamp_min(EPS)).sqrt())))
    if rows:
        with path.open('w',newline='',encoding='utf8') as f:
            writer = csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    return result


def analyze(w,data,tag,run,out,seed,ks):
    assert set(data[0]['doc']).isdisjoint(data[1]['doc'])
    stats = []
    for batch in data:
        doc_ids = {s:i for i,s in enumerate(sorted(set(batch['doc'])))}
        docs = torch.tensor([doc_ids[s] for s in batch['doc']],device=w[0].device)
        x,ids,p = (batch[k].to(docs.device) for k in ('x','ids','p'))
        stats.append(statistics(w,x,ids,p,docs))
    cal,dev = stats
    summary = dict(layer=tag,seed=seed,tokens=[len(b['x']) for b in data],
                   documents=[len(st['docs']) for st in stats],
                   rare_lt8=int((cal['co'].diag()<8).sum()),maps={})
    ordered = centers(cal,max(ks))
    for k in ks:
        for width,mapping in enumerate(sparse(cal['gram'],ordered[:k],4),1):
            if width==3:
                continue
            key = f'{tag}_K{k:03d}_S{width}'
            summary['maps'][key] = [float(error(st['gram'],mapping)) for st in stats]
            torch.save({k:v.cpu() for k,v in mapping.items()},run/(key+'.pt'))
    print(summary,flush=True)
    summary['pairs'] = pairs(w,cal,dev,seed,out/f'geometry_{tag}.csv')
    return summary


@torch.no_grad()
def main():
    from mosaic19.model19 import load_experts
    parser = argparse.ArgumentParser()
    parser.add_argument('--layer',type=int,required=True)
    args = parser.parse_args()
    tag = f'L{args.layer:02d}'
    start = time.monotonic()
    out,run = Path('summaries'),Path('runs/geometry')
    for path in (out,run):
        path.mkdir(exist_ok=True,parents=True)
    data = [torch.load(f'data/{tag}_{split}.pt',map_location='cpu',weights_only=True)
            for split in ('calibration','dev')]
    assert all(b['layer']==args.layer for b in data)
    w = load_experts('model',args.layer,device='cuda')
    summary = analyze(w,data,tag,run,out,1903,[128,80,64,32])
    torch.cuda.synchronize()
    summary.update(seconds=time.monotonic()-start,torch=str(torch.__version__),
                   peak_alloc=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())
    (out/f'geometry_{tag}.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf8')
    print(summary)


if __name__ == '__main__':
    main()
