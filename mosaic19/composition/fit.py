"""Train static sparse maps by coordinate descent with an exact route-union penalty."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn.functional import silu
from .bench import load, sha


def chunks(data, bank, size=128):
    g,u,d = bank
    for t in range(0,len(data['x']),size):
        x,r,p,y = (data[key][t:t+size].to(g.device) for key in ('x','ids','p','y'))
        v = silu(x @ g.mT) * (x @ u.mT)
        b = (v @ d.mT).transpose(0,1).float()
        yield b,r,p,y.float()


def stats(data, bank, experts):
    k = len(bank[0])
    gram = bank[0].new_zeros(experts,k,k,dtype=torch.float)
    rhs = gram.new_zeros(experts,k)
    energy = gram.new_zeros(experts)
    for b,r,p,y in chunks(data,bank):
        scale = p.square()
        cross = y @ b.mT
        bb = b @ b.mT
        for i in range(r.shape[1]):
            gram.index_add_(0,r[:,i],bb*scale[:,i,None,None])
        rhs.index_add_(0,r.flatten(),(cross*scale[...,None]).flatten(0,1))
        energy.index_add_(0,r.flatten(),(scale*y.square().sum(2)).flatten())
    return tuple(v.cpu().double().numpy() for v in (gram,rhs,energy))


def optimize(stat, routes, initial, penalty, sweeps=3, seed=1901):
    # Work in units of average p²-weighted target energy per expert call.
    gram,rhs,energy = stat
    ids = initial.numpy().copy()
    e,s = ids.shape
    k = gram.shape[-1]
    r = routes.numpy()
    assert np.all(np.diff(np.sort(r,axis=1),axis=1)>0)
    # Some source maps pad unused slots with a repeat. Start seen rows with
    # distinct candidates. Unseen experts retain the complete original map.
    for i,row in enumerate(ids):
        if energy[i]>0 and len(set(row))<s:
            ids[i] = list(dict.fromkeys([*row,*range(k)]))[:s]
    members = [np.where(r==i)[0] for i in range(e)]
    rng = np.random.default_rng(seed)
    count = np.zeros((len(r),k),dtype=np.int32)
    for i,t in enumerate(members):
        count[np.ix_(t,ids[i])] += 1
    unit = energy.sum()/r.size
    assert unit>0
    reg = gram.copy()
    diag = np.arange(k)
    reg[:,diag,diag] += 1e-4 * gram.trace(axis1=1,axis2=2)[:,None]/k + unit*1e-9
    coef = np.zeros((e,s))
    history = []
    for _ in range(sweeps):
        for i in rng.permutation(e):
            t = members[i]
            if not len(t):
                continue
            g,h = reg[i],rhs[i]
            for slot in rng.permutation(s):
                rest = np.delete(ids[i],slot)
                old = ids[i,slot]
                count[t,old] -= 1
                # Schur complement gives optimum ridge gain for every replacement.
                cross = g[:,rest]
                proj = np.linalg.solve(g[np.ix_(rest,rest)],cross.T)
                residual = h - h[rest] @ proj
                variance = g.diagonal() - (cross*proj.T).sum(axis=1)
                score = residual**2/np.maximum(variance,unit*1e-12)
                score -= unit*penalty*(count[t]==0).sum(axis=0)
                score[rest] = -np.inf
                best = score.argmax()
                ids[i,slot] = best
                count[t,best] += 1
            a = ids[i]
            coef[i] = np.linalg.solve(g[np.ix_(a,a)],h[a])
        gain = (coef*np.take_along_axis(rhs,ids,axis=1)).sum()
        calls = int(np.count_nonzero(count))
        history.append(dict(calls=calls/len(r),
                            objective=float(1-gain/energy.sum()+penalty*calls/r.size)))
    return torch.from_numpy(ids), torch.from_numpy(coef).float(), history


def metrics(data, bank, maps):
    # Dense evaluator independent of sparse dispatch, restricted to dev.
    results = [[] for _ in maps]
    for b,r,p,y in chunks(data,bank):
        target = (p[...,None]*y).sum(1)
        for out,(ids,c) in zip(results,maps):
            ids,c = ids.to(r.device),c.to(r.device)
            a = b.new_zeros(*r.shape,len(bank[0])).scatter_add_(2,ids[r],c[r])
            used = torch.zeros_like(a,dtype=torch.bool).scatter_(2,ids[r],True)
            pred = a @ b
            mix = (p[...,None]*pred).sum(1)
            out.append(torch.stack([(mix-target).square().sum(1),target.square().sum(1),
                                    (pred-y).square().sum((1,2)),y.square().sum((1,2)),
                                    used.any(1).sum(1)],1).cpu())
    docs = np.asarray(data['doc'])
    for chunks_out in results:
        vals = torch.cat(chunks_out).double().numpy()
        err,base,ex,exbase,calls = vals.sum(0)
        yield dict(moe=float(np.sqrt(err/base)),expert=float(np.sqrt(ex/exbase)),
                   calls=float(calls/len(vals)),p95_calls=float(np.percentile(vals[:,4],95)),
                   docs={str(d):vals[docs==d].sum(0).tolist()+[int((docs==d).sum())]
                         for d in np.unique(docs)})


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('path',type=Path)
    parser.add_argument('--layer',type=int,default=0)
    parser.add_argument('--penalty',type=float,nargs='+',default=[0,.001,.01,.1,1.])
    args = parser.parse_args()
    torch.set_num_threads(1)
    layer = f'L{args.layer:02d}'
    assert layer in args.path.stem
    obj = load(args.path)
    assert obj.get('left') is None
    if 'gate' in obj:
        bank = tuple(obj[q].cuda() for q in ('gate','up','down'))
    else:
        from mosaic19.model19 import load_experts
        bank = tuple(v[obj['centers'].cuda()] for v in load_experts('model',args.layer,device='cuda'))
    paths = [Path(f'data/{layer}_{split}.pt') for split in ('train','dev')]
    train,dev = map(load,paths)
    assert train['layer']==dev['layer']==args.layer
    ids,c = obj['ids'].long(),obj['coef'].float()
    start = time.perf_counter()
    stat = stats(train,bank,len(ids))
    maps = [(ids,c)]
    rows = [dict(penalty=None)]
    tag = args.path.parent.name+'_'+args.path.stem
    folder = Path('runs/composition')
    folder.mkdir(parents=True,exist_ok=True)
    for lam in args.penalty:
        new,a,history = optimize(stat,train['ids'],ids,lam)
        new[stat[2]==0] = ids[stat[2]==0]
        a[stat[2]==0] = c[stat[2]==0]
        maps.append((new,a))
        path = folder/f'{tag}_p{lam:g}.pt'
        torch.save(dict(ids=new,coef=a),path)
        rows.append(dict(penalty=lam,history=history,map_sha=sha(path)))
    fit_s = time.perf_counter()-start
    for row,quality in zip(rows,metrics(dev,bank,maps)):
        row.update(quality)
        print(row['penalty'],row['calls'],row['moe'],flush=True)
    result = dict(tag=tag,source_sha=sha(args.path),train_sha=sha(paths[0]),dev_sha=sha(paths[1]),
                  tokens=[len(q['x']) for q in (train,dev)],fit_s=fit_s,
                  unseen=int((stat[2]==0).sum()),rows=rows)
    dst = Path('summaries',f'C_fit_{tag}.json')
    dst.parent.mkdir(exist_ok=True)
    dst.write_text(json.dumps(result,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    main()
