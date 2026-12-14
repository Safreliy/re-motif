"""Exploratory cross-method Q4-head contrasts from the frozen intervention archive."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import recount,stats
else:
    import recount,stats


def compare(main,damage):
    source = {r['id']:r for r in recount.read_jobs(main)
              if r['phase']=='test' and r['shot']==20}
    levels,_ = stats.cube(source.values())
    assert levels==dict(task=list(range(16,20)),seed=list(range(200,220)),rep=list(range(5)))
    arrays = {m:np.full((4,20,5),np.nan) for m in stats.METHODS}
    costs = {}
    with gzip.open(damage/'raw.jsonl.gz','rt') as f:
        for row in map(json.loads,f):
            gpu = source.pop(row['id'])
            assert all(row[k]==gpu[k] for k in ('task','seed','rep','method','n'))
            assert row['gpu_hash']==gpu['pred_hash'] and row['n']==500
            m = row['method']
            correct = row['quant']['q4_head']
            assert 0<=correct<=500
            arrays[m][row['task']-16,row['seed']-200,row['rep']] = correct*.2
            shared = 256+16*64+(8*4*4 if m[0]=='h' else 0)
            head = ((325*4+7)//8)*8+2*32
            private = 5*8+head+512*((3 if m[0]=='h' else 16)+(2 if m[1]=='l' else 0))
            assert [shared,private]==row['bits']['q4_head']
            costs[m] = dict(shared=shared,private=private,head=head,
                            total={n:shared+n*private for n in (1,16,100)})
    assert not source and all(np.isfinite(x).all() for x in arrays.values())
    return dict(levels=levels,costs=costs,accuracy={m:stats.interval(x) for m,x in arrays.items()},
                contrasts={'hl-'+m:stats.interval(arrays['hl']-arrays[m],3) for m in ('ff','fl','hf')})


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('main',type=Path)
    p.add_argument('damage',type=Path)
    args = p.parse_args()
    print(json.dumps(compare(args.main,args.damage),indent=2,sort_keys=True))
