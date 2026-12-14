"""Validation-only shared and matched frozen libraries, discrete readout, no test access."""
from collections import defaultdict
import gzip
import hashlib
from itertools import product
import json
from pathlib import Path
import sys

from confirm_gpu import MAIN, ROOT, adapt, selected

MODES=('own','shared','rms')
SHAPES=list(product((64,256),(8,16),(5,20,100)))


def plan():
    cfg=selected()
    for seed in range(100,103):
        for w,l,shot in SHAPES:
            base=dict(cfg,W=w,L=l)
            if l==8 and (w,shot)!=(64,20):
                for row in adapt(f'directhead_{w}',dict(base,lr=.001),seed,'head',None,
                                 [shot],3,phase='val'):
                    yield dict(row,export=False)
            for mode,m in product(MODES,MAIN):
                if m=='hl' and (mode=='shared' or shot==20):
                    continue
                source=f"v08_cifar_{m if mode=='own' else 'hl'}_{seed}"
                hier=m.startswith('h')
                method=m if mode!='rms' else 'rms_defs' if hier else 'rms'
                conf=dict(base,cell=m,variant=mode,hier=hier,train_head=False,
                          route='fixed' if m.endswith('f') else 'learned')
                for row in adapt(f'fixed_{mode}_{m}_{w}x{l}',conf,seed,method,source,
                                 [shot],3,phase='val'):
                    yield dict(row,export=False)


def summary():
    import numpy as np
    from bits import count
    from stats import interval
    root=ROOT/'discrete_val'
    expected=list(plan())
    assert json.loads((root/'discrete_val.json').read_bytes())==expected
    for src in {r['source'] for r in expected if r['source']}:
        p=src+'.json'
        assert (root/'libraries'/p).read_bytes()==(ROOT/'val2'/'libraries'/p).read_bytes()
    grid=defaultdict(lambda:defaultdict(dict))
    heads={}
    for q in ('discrete_val','headless','check_controls'):
        with gzip.open(ROOT/q/'logs.jsonl.gz') as f:
            for r in map(json.loads,f):
                c=r['config']
                w,l,shot=c['W'],c['L'],r['shot']
                if r['phase']!='val' or r['dataset']!='cifar' or (w,l,shot) not in SHAPES:
                    continue
                key=(r['task'],r['seed'],r['rep'])
                assert r['task'] in range(12,16) and r['seed'] in range(100,103)
                if r['method']=='head':
                    assert c['lr']==.001 and (w,shot,key) not in heads
                    heads[w,shot,key]=r
                    continue
                if q=='check_controls':
                    continue
                if q=='headless' and c['variant'] not in ('own','rms_defs'):
                    continue
                assert not c['train_head']
                bucket=grid[w,l,shot][key]
                mode='rms' if c['variant']=='rms_defs' else c['variant']
                assert (mode,c['cell']) not in bucket
                bucket[mode,c['cell']]=r
                if mode=='own' and c['cell']=='hl':
                    bucket['shared','hl']=r
    assert set(grid)==set(SHAPES) and len(heads)==216
    # Restrict comparison to fields that determine initialization, inputs and optimization.
    for seed,rep,task in product(range(100,103),range(3),range(12,16)):
        prior=heads[64,20,(task,seed,rep)]
        reference=heads[64,5,(task,seed,rep)]
        assert prior['code']==reference['code']
        ignore={'shot','id','family','export','examples','bench'}
        normalize=lambda r:{k:v for k,v in r['config'].items() if k not in ignore}
        assert normalize(prior)==normalize(reference)
        assert prior['config']['tasks']==[12,13,14,15] and prior['batch']==100
    out={}
    for (w,l,shot),g in sorted(grid.items()):
        assert len(g)==36
        for key,rows in g.items():
            assert set(rows)==set(product(MODES,MAIN))
            for mode in ('shared','rms'):
                for a,b in (('ff','fl'),('hf','hl')):
                    assert rows[mode,a]['library_hash']==rows[mode,b]['library_hash']
            all_rows=[*rows.values(),heads[w,shot,key]]
            assert all(r['steps']==200 for r in all_rows)
            for field in ('support','query'):
                assert all(r[field]==all_rows[0][field] for r in all_rows)
        coords=sorted(g)
        accuracy={'head':np.array([100*heads[w,shot,k]['acc'] for k in coords]).reshape(4,3,3)}
        bits={}
        contrasts={}
        for mode in MODES:
            for cell in MAIN:
                cfg=g[coords[0]][mode,cell]['config']
                bits[cell]={n:count(cfg,n)['total'] for n in (1,16,100)}
                accuracy[mode+'/'+cell]=np.array([100*g[k][mode,cell]['acc'] for k in coords]).reshape(4,3,3)
            ff,fl,hf,hl=[accuracy[mode+'/'+m] for m in MAIN]
            for name,value in [('hl-ff',hl-ff),('hl-fl',hl-fl),('hl-hf',hl-hf),
                               ('interaction',hl-hf-fl+ff),('hierarchy',(hf+hl-ff-fl)/2),
                               ('hl-head',hl-accuracy['head'])]:
                contrasts[mode+'/'+name]=value
        contrasts['rms-shared/hierarchy']=contrasts['rms/hierarchy']-contrasts['shared/hierarchy']
        contrasts['rms-shared/hl']=accuracy['rms/hl']-accuracy['shared/hl']
        assert len(contrasts)==20
        out[f'{w}x{l}/{shot}']=dict(bits=bits,mean_pct={k:float(v.mean()) for k,v in accuracy.items()},
                                     paired_pp={k:interval(v,240) for k,v in contrasts.items()})
    return out


if __name__=='__main__':
    if '--audit' in sys.argv:
        print(json.dumps(summary(),indent=1))
    else:
        q=list(plan())
        assert len(q)==len({j['id'] for j in q})==1161
        raw=(json.dumps(q,indent=1)+'\n').encode()
        Path('discrete_val.json').write_bytes(raw)
        print(len(q),sum(r['steps'] for r in q),hashlib.sha256(raw).hexdigest())
