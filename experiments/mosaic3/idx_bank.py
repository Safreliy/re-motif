"""A separate validation-only 2x2 of frozen rows and frozen L2 definitions."""
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sys

from confirm_gpu import ROOT, adapt, selected

VARIANTS=('hl','rms_defs','random_defs','rms')
DOMAINS=('mnist','fashion')


def jobs():
    for seed in range(200,210):
        src=f'main_cifar_hl_{seed}'
        for ds in DOMAINS:
            for readout in ('fixed','trained'):
                cfg=dict(selected(),readout=readout,train_head=readout=='trained',
                         route='learned',hier=True)
                for variant in VARIANTS:
                    for j in adapt('idxbank_'+readout,cfg,seed,variant,src,[50],5,
                                   domain=ds,phase='val'):
                        yield dict(j,export=False,examples=False)


def audit():
    import numpy as np
    from stats import interval
    from bits import count
    root=ROOT/'idx_bank'
    plan=list(jobs())
    assert json.loads((root/'idx_bank.json').read_bytes())==plan
    expected={j['id']:j for j in plan}
    for s in range(200,210):
        filename=f'main_cifar_hl_{s}.json'
        assert (root/'libraries'/filename).read_bytes()==(ROOT/'main'/'libraries'/filename).read_bytes()
    grid=defaultdict(lambda:defaultdict(dict))
    libraries=defaultdict(set)
    with gzip.open(root/'logs.jsonl.gz') as raw:
        for r in map(json.loads,raw):
            cfg=r['config']
            j=expected.pop(cfg['id'])
            assert all(cfg[k]==v for k,v in j.items())
            assert r['phase']=='val' and r['n']==5000 and r['support']['n']==500
            assert r['steps']==200 and r['batch']==128 and cfg['C']==10
            grid[r['dataset']][r['seed'],r['rep']][cfg['readout'],r['method']]=r
            libraries[r['seed'],r['method']].add(r['library_hash'])
    assert not expected and len(libraries)==40 and all(len(a)==1 for a in libraries.values())
    result={}
    for ds in DOMAINS:
        group=grid[ds]
        assert len(group)==50
        for rows in group.values():
            assert len(rows)==8
            for field in ('support','query'):
                assert all(r[field]==next(iter(rows.values()))[field] for r in rows.values())
        acc={}
        contrasts={}
        bits={}
        for read in ('fixed','trained'):
            for v in VARIANTS:
                acc[read+'/'+v]=np.asarray([100*group[k][read,v]['acc'] for k in sorted(group)]).reshape(1,10,5)
            a,b,c,d=(acc[read+'/'+v] for v in VARIANTS)
            for name,x in [('hl-rms',a-d),('hl-rms_defs',a-b),('hl-random_defs',a-c),
                           ('bank',(a+c-b-d)/2),('definitions',(a+b-c-d)/2),
                           ('interaction',a-b-c+d)]:
                contrasts[read+'/'+name]=interval(x,32)
            bits[read]=count(group[200,0][read,'hl']['config'])['total']
        for v in VARIANTS:
            contrasts['fixed-trained/'+v]=interval(acc['fixed/'+v]-acc['trained/'+v],32)
        assert len(contrasts)==16
        result[ds]=dict(mean_pct={k:float(x.mean()) for k,x in acc.items()},paired_pp=contrasts,bits=bits)
    return result


if __name__=='__main__':
    if '--audit' in sys.argv:
        print(json.dumps(audit(),indent=1))
    else:
        q=list(jobs())
        assert len(q)==len({j['id'] for j in q})==800
        raw=(json.dumps(q,indent=1)+'\n').encode()
        Path('idx_bank.json').write_bytes(raw)
        print(len(q),sum(j['steps'] for j in q),hashlib.sha256(raw).hexdigest())
