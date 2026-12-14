"""Batched GPU training, adapted from neural_mosaic.runs_gpu.train."""
import hashlib
import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from ..neural_mosaic.baselines import MLP
from ..neural_mosaic.runs_gpu.train import nmse
from . import tasks
from .motif import Mosaic


def atomic(path, obj, lines=False):
    tmp = path.with_suffix('.tmp')
    def encode(x):
        return json.dumps(x, allow_nan=False, separators=(',', ':'))
    with tmp.open('w', encoding='utf8', newline='\n') as f:
        for item in obj if lines else [obj]:
            f.write(encode(item)+'\n')
    tmp.replace(path)


@lru_cache(None)
def batch(phase, w):
    n = 256 if phase == 'source' else 32
    data, meta = [], []
    for family in ['local', 'remote']:
        data.append(tasks.data(phase, w, 0, n, family))
        h = tasks.split_hash(phase, w, family)
        meta.extend(dict(family=family, program_id=p, split_hash=h)
                    for p in tasks.program_ids(phase, family))
    return meta, tuple(torch.from_numpy(np.concatenate(z)) for z in zip(*data))


def map_seed(bank_seed, program_id, w, l):
    name = f'm2/{bank_seed}/{program_id}/{w}/{l}'
    return int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)


def fit(model, x, y, steps):
    groups = [dict(params=[p], lr=.1 if name in ('logits', 'routes') else .02)
              for name,p in model.named_parameters()]
    opt = torch.optim.Adam(groups)
    trace = []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    start = time.perf_counter()
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        tau = 1 - .75*i/(steps-1)
        loss = nmse(model(x, tau=tau), y).mean()
        loss.backward()
        if i in (0, 1, 9, steps//2, steps-1):
            trace.append(dict(i=i, loss=loss.item(), grad={
                name: [p.grad.norm().item(), p.grad.var(unbiased=False).item()]
                for name,p in model.named_parameters()}))
        opt.step()
    torch.cuda.synchronize()
    return dict(seconds=time.perf_counter()-start, peak_bytes=torch.cuda.max_memory_allocated(),
                baseline=baseline, peak_reserved=torch.cuda.max_memory_reserved(), trace=trace)


def control(bank, initial, seed, method):
    if method == 'random':
        return initial
    if method == 'rms':
        return initial*(bank.norm(dim=-1,keepdim=True)/initial.norm(dim=-1,keepdim=True).clamp_min(1e-12))
    if method == 'shuffle':
        rng = torch.Generator().manual_seed(seed+77)
        # Permute each coordinate independently across types, preserving marginals.
        perm = torch.stack([torch.randperm(bank.size(1), generator=rng)
                            for _ in range(bank.size(2))], 1)
        return bank.gather(1, perm[None])
    return bank


def build(cfg, seeds, bank, initial):
    g,w,l,k,s,m = (cfg[key] for key in ['geometry','W','L','k','bank_seed','method'])
    if m == 'mlp':
        return MLP(w,16,len(seeds),s)
    mode = m if m in ('source','joint','independent','random') else 'transfer'
    weights = control(bank,initial,s,m) if mode=='transfer' else None
    return Mosaic(g,w,l,k,len(seeds),mode,s,weights,gain=1.5*cfg['scale'],
                  address=cfg['address'],layout_seed=cfg['layout_seed'],map_seed=seeds)


def diagnose(model,x,y):
    # Gradients of sum of per-task NMSE w.r.t. post-tanh states, on support.
    x = x.detach().requires_grad_()
    if isinstance(model, MLP):
        h = x.bmm(model.w1).tanh()
        states = [h,h.bmm(model.w2).tanh()]
    else:
        states = model.graph.trace(x,model.decode(model.indices()).detach())
    grads = torch.autograd.grad(nmse(states[-1],y).sum(),states)
    def layer(a,g):
        return dict(variance=a.var((1,2),unbiased=False).tolist(),
                    saturated=(a.abs()>.95).float().mean((1,2)).tolist(),
                    grad_variance=g.var((1,2),unbiased=False).tolist())
    return [layer(a.detach(),g) for a,g in zip(states,grads)]


def run_group(cfg, root, key, bank=None, initial=None, source=None, export=False):
    phase,w,l,s,m = (cfg[name] for name in ['phase','W','L','bank_seed','method'])
    meta, arrays = batch(phase,w)
    seeds = [map_seed(s,p['program_id'],w,l) for p in meta]
    model = build(cfg,seeds,bank,initial)
    if phase == 'source':
        initial = model.bank.detach().clone()
    tiled = hasattr(model,'logits')
    before = model.indices().tolist() if tiled else None
    model.cuda().float()
    x,y,xq,yq = [a.cuda() for a in arrays]
    steps = 600 if phase=='source' else 200
    stats = fit(model,x,y,steps)
    layers = diagnose(model,x,y)
    mlp = isinstance(model, MLP)
    cost = dict(map_bits=0,map_breakdown={},params=32*w,mac=32*w,bank_bits=0) if mlp else model.cost()
    with torch.no_grad():
        pred = model(xq,selection='hard')
        hard = nmse(pred,yq).tolist()
        soft = nmse(model(xq,tau=.25,selection='soft'),yq).tolist()
        support = nmse(model(x,selection='hard'),y).tolist()
        odd = (pred+model(-xq,selection='hard')).abs().max().item()
        rel = f"checkpoints/{cfg['run_id']}/{key}"
        path = rel+'.json'
        rows = []
        for j,p in enumerate(meta):
            sample = f'{rel}_{j}.json' if export and not mlp and j in (0,len(meta)//2) else None
            row = dict(**cfg,**cost,**p,map_seed=seeds[j],shots=x.size(1),queries=xq.size(1),
                       updates=steps,nmse=hard[j],soft_nmse=soft[j],train_nmse=support[j],
                       seconds=stats['seconds'],peak_bytes=stats['peak_bytes'],batch_tasks=len(meta),
                       task=j,diagnostic=path,checkpoint=path,model=sample,source=source)
            rows.append(row)
            if sample:
                atomic(root/sample,dict(**model.export(task=j),x=xq[j,:3].tolist(),
                       y=yq[j,:3].tolist(),pred=pred[j,:3].tolist(),meta=row))
        if tiled:
            weights = dict(indices=model.indices().tolist(),bank=model.bank.tolist())
        else:
            weights = {n:v.tolist() for n,v in model.named_parameters()}
        atomic(root/path,dict(**cfg,**stats,**weights,**cost,layers=layers,odd_residual=odd,
                              initial_indices=before,source=source,map_seeds=seeds,
                              programs=[p['program_id'] for p in meta]))
        print(key,cfg['geometry'],cfg['address'],cfg['k'],s,m,w,l,cfg['scale'],
              np.mean(hard),round(stats['seconds'],3),flush=True)
        if phase=='source':
            return rows, model.bank.detach().cpu(),initial,path
        return rows
