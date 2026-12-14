"""Exploratory paired variance and stratified query resampling (after freeze)."""
import argparse
import base64
import itertools
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import data, recount, stats
else:
    import data, recount, stats


def components(values):
    """Orthogonal effects of the three crossed axes. Weighted by observed cells."""
    x = np.asarray(values, float)
    if x.ndim!=3:
        raise ValueError(x.shape)
    effects = {():x.mean()}
    result = {}
    for n in range(1,4):
        for axes in itertools.combinations(range(3),n):
            other = tuple(j for j in range(3) if j not in axes)
            effect = x.mean(axis=other,keepdims=True)
            for sub,v in effects.items():
                if set(sub).issubset(axes):
                    effect = effect-v
            effects[axes] = effect
            k = '*'.join(stats.FACTORS[a] for a in axes)
            result[k] = float(np.mean(effect**2))
    if not np.isclose(sum(result.values()),x.var(),rtol=1e-12,atol=1e-12):
        raise ValueError('variance decomposition failed')
    return dict(total=float(x.var()),terms=result)


def percentiles(x):
    lo,hi = np.quantile(x,[.025,.975])
    return dict(lo=float(lo),hi=float(hi),sd=float(np.std(x,ddof=1)))


def resample(hit,y,count=10000):
    """Bootstrap complete crossed factors, preserving pairing at every query."""
    t,s,r,q,m = hit.shape
    rng = np.random.Generator(np.random.PCG64(733120))
    def weights(k):
        return rng.multinomial(k,np.full(k,1./k),size=count)/k
    tasks = weights(t)
    bank_rep = (weights(s)[:,:,None]*weights(r)[:,None,:]).reshape(count,s*r)
    fixed = np.zeros((count,m))
    resampled = np.zeros_like(fixed)
    for j in range(t):
        query_weights = np.zeros((count,q))
        for c in np.unique(y[j]):
            mask = y[j]==c
            n = int(mask.sum())
            query_weights[:,mask] = weights(n)*(n/q)
        responses = hit[j].reshape(s*r,q*m).astype(float)
        for k in range(0,count,256):
            batch = slice(k,k+256)
            means = (bank_rep[batch]@responses).reshape(-1,q,m)
            fixed[batch] += tasks[batch,j,None]*means.mean(1)
            resampled[batch] += tasks[batch,j,None]*np.einsum('bq,bqm->bm',query_weights[batch],means)
    return {key:dict(fixed=percentiles(fixed @ v*100),resampled=percentiles(resampled @ v*100))
            for key,v in stats.CONTRASTS.items()}


def analyze(pred,y,count=10000):
    hit = pred==y[:,None,None,:,None]
    acc = hit.mean(axis=3)*100
    spread = {k:components(acc @ w) for k,w in stats.CONTRASTS.items()}
    pairs = {}
    for a,b in itertools.combinations(range(4),2):
        u,v = hit[...,a],hit[...,b]
        def pct(mask):
            return float(mask.mean()*100)
        pairs[stats.METHODS[a]+'-'+stats.METHODS[b]] = dict(
            agree=pct(pred[...,a]==pred[...,b]),both=pct(u&v),neither=pct(~u&~v),
            first_only=pct(u&~v),second_only=pct(v&~u))
    return dict(samples=count,variance_pp2=spread,pairs_pct=pairs,bootstrap_pp=resample(hit,y,count))


def calculate(root,rows,count):
    levels,x = stats.cube(rows)
    lookup = {tuple(r[k] for k in stats.FACTORS)+(r['method'],):r for r in rows}
    shape = x.shape[:3]+(500,4)
    pred = np.empty(shape,dtype='u1')
    y = []
    for i,t in enumerate(levels['task']):
        _,labels,ids = data.load(root,'cifar',t,'test')
        y.append(labels)
        for j,s in enumerate(levels['seed']):
            for k,r in enumerate(levels['rep']):
                for a,m in enumerate(stats.METHODS):
                    z = lookup[t,s,r,m]
                    raw = base64.b64decode(z['pred_b64'],validate=True)
                    if data.idhash(ids)!=z['query']['ids_hash'] or recount.sha(raw)!=z['pred_hash']:
                        raise ValueError('hash mismatch')
                    pred[i,j,k,:,a] = np.frombuffer(raw,np.uint8)
    y = np.stack(y)
    if not np.allclose(100*(pred==y[:,None,None,:,None]).mean(axis=3),x):
        raise ValueError('query-level accuracy differs from counts')
    return analyze(pred,y,count)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('main',type=Path)
    p.add_argument('root',type=Path)
    p.add_argument('--count',type=int,default=10000)
    a = p.parse_args()
    rows = [r for r in recount.read_jobs(a.main) if r['phase']=='test']
    result = {k:calculate(a.root,[r for r in rows if r['shot']==k],a.count) for k in (5,20,100)}
    print(json.dumps(result,sort_keys=True,indent=2))
