"""Replay the pre-specified HL head-only Q4 case independently with NumPy."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

if __package__:
    from . import recount,reference
else:
    import recount,reference


def quant(z):
    x = np.asarray(z,dtype=np.float32)
    scale = max(abs(x).max(),np.float32(1e-12))/np.float32(7)
    return (np.rint(x/scale).clip(-7,7)*scale).astype(np.float64)


def verify(root,main,damage):
    target = {r['id']:r for r in recount.read_jobs(main)
              if r['method']=='hl' and r['shot']==20 and r['phase']=='test'}
    with gzip.open(damage/'raw.jsonl.gz','rt') as f:
        raw = {r['id']:r for r in map(json.loads,f) if r['method']=='hl'}
    assert len(raw)==400 and raw.keys()==target.keys()
    losses = np.full((4,20,5),np.nan)
    differences = []
    archive = main/'models.jsonl.gz'
    with gzip.open(archive,'rt') as stream:
        for net in map(json.loads,stream):
            if net['id'] not in target:
                continue
            key = net['id']
            row = target.pop(key)
            assert (net['W'],net['L'],net['M'],net['K'],net['C'])==(64,8,8,16,5)
            x,y,_ = recount.query(root,'cifar',row['task'],'test',64)
            assert row['correct']==raw[key]['correct']
            q = dict(net,head=quant(net['head']),bias=quant(net['bias']))
            pred = reference.infer(q,x).argmax(1)
            n = int((pred==y).sum())
            if n!=raw[key]['quant']['q4_head']:
                differences.append(key)
            losses[row['task']-16,row['seed']-200,row['rep']] = (row['correct']-n)*.2
    assert not target and np.isfinite(losses).all()
    se = (losses.mean((1,2)).var(ddof=1)/4 + losses.mean((0,2)).var(ddof=1)/20
          + losses.mean((0,1)).var(ddof=1)/5)**.5
    half = se*t.ppf(1-.025/28,3)
    # Header, K=16 pairs, M=8 quadruples over K; then labels, head, scales and addresses.
    shared = 256+16*2*32+8*4*4
    main_bits = shared+16*(40+325*32+512*5)
    q4_bits = shared+16*(40+8*((325*4+7)//8)+2*32+512*5)
    return dict(count=int(losses.size),queries=500*int(losses.size),different_counts=differences,
                loss_pp=float(losses.mean()),adjusted=[float(losses.mean()-half),float(losses.mean()+half)],
                fp32_bits16=main_bits,q4_bits16=q4_bits)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('images',type=Path)
    p.add_argument('main',type=Path)
    p.add_argument('damage',type=Path)
    args = p.parse_args()
    print(json.dumps(verify(args.images,args.main,args.damage),sort_keys=True,indent=2))
