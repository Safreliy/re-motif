"""Post hoc paired time budgets using only the original 3x3 control trajectories."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import numpy as np

from . import controls, coverage, load_tasks, orders, pipeline
from .panel import tensor
from .raw import check, sha


def select(x, steps, cap):
    times = x['times']
    check(np.isfinite(times).all() and (np.diff(times,axis=-1)>=0).all(), 'invalid time order')
    idx = (times<=cap[...,None]).sum(axis=-1)-1
    mask = idx>=0
    def take(key):
        return np.take_along_axis(x[key],idx[...,None],axis=-1)[...,0]
    return mask, dict(seconds=take('times'), accuracy=take('curves'), steps=np.asarray(steps)[idx])


def compare(a, b):
    cap = np.minimum(a[0]['times'][...,-1],b[0]['times'][...,-1])
    left, x = select(*a,cap)
    right, y = select(*b,cap)
    mask = left & right
    def avg(values):
        return float(values[mask].mean()) if mask.any() else None
    def stats(row):
        return dict(steps_hist=dict(sorted(Counter(row['steps'][mask].tolist()).items())),
                    **{k:avg(v) for k,v in row.items()})
    gap = x['seconds']-y['seconds']
    return dict(n=int(mask.size),matched=int(mask.sum()),coverage=float(mask.mean()),
                budget=avg(cap),NC=stats(x),other=stats(y),seconds_gap=avg(gap),
                abs_seconds_gap=avg(abs(gap)),difference_pp=avg(x['accuracy']-y['accuracy']))


def report(rows):
    out={'c100':{},'c10all':{}}
    seeds,seqs=[0,1,2],orders()[:3]
    for k in (20,100):
        index=controls.verify([r for r in rows if r['k']==k],seqs,seeds)
        for domain in out:
            cells={}
            for method in ('NC','NR','LC','cnn','plain_C'):
                mode='_'+controls.methods()[method][2]
                sub={(mode,s,o,t):r for (label,s,o,t),r in index.items() if label==method}
                scores=tensor(sub,seqs,seeds,[0,1,2],mode,domain=='c10all')
                cells[method]=(scores,next(iter(sub.values()))['steps'])
            out[domain][str(k)]={m:compare(cells['NC'],v) for m,v in cells.items() if m!='NC'}
    return out


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('experiments/mosaic6/results'))
    p.add_argument('--out',type=Path,default=Path('scratch/independent'))
    args=p.parse_args()
    plans=coverage.expected(args.root/'lock.json',args.root/'schedule.zip')
    tags=[f'{t}s{i:02}' for t in ('m20','m100','c20','c100') for i in range(3)]
    rows,audit=pipeline.validate(plans,args.root,tags,load_tasks('docs/mosaic5/splits.json'))
    args.out.mkdir(parents=True,exist_ok=True)
    encode=lambda x:(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2)+'\n').encode()
    print('audit-controls',sha(encode(audit)))
    raw=encode(report(rows))
    tmp=args.out/'pairtime.partial'
    tmp.write_bytes(raw)
    tmp.replace(args.out/'pairtime.json')
    print('pairtime',sha(raw))


if __name__=='__main__':
    main()
