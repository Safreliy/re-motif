"""Additional validation only. Compare shape-specific training and strictly discrete transfer."""
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sys

from confirm_gpu import ROOT, produce, selected
from direct_rms import jobs


def plan():
    # The 64x8 run is already present. Reuse its logs, including its library.
    scale = [j for j in produce('scale', selected()) if (j['W'],j['L'])!=(64,8)]
    headless = []
    for j in jobs():
        if j['cell']!='hl':
            continue
        j.update(id='discrete_'+j['id'],family='discrete_'+j['family'],train_head=False)
        headless.append(j)
    return dict(scale=scale,headless=headless)


def summarize():
    import numpy as np
    from stats import interval
    from bits import count
    grid=defaultdict(lambda:defaultdict(dict))
    base=plan()
    source={}
    for name in ('direct_rms','scale','headless'):
        folder=ROOT/name
        if name in base:
            assert json.loads((folder/(name+'.json')).read_bytes())==base[name]
        if name!='scale':
            for p in (folder/'libraries').glob('*.json'):
                assert p.read_bytes()==(ROOT/'val2'/'libraries'/p.name).read_bytes()
        with gzip.open(folder/'logs.jsonl.gz') as f:
            for row in map(json.loads,f):
                cfg=row['config']
                if cfg.get('pretrain'):
                    assert name=='scale' and cfg['tasks']==list(range(12))
                    source[cfg['id']]=row['train_s']
                    continue
                assert row['phase']=='val' and cfg['train_head']==(name!='headless')
                if row['dataset']=='cifar':
                    assert row['task'] in range(12,16)
                cell=cfg.get('cell',row['method'])
                key=f"{row['dataset']}/{cfg['W']}x{cfg['L']}/{cell}"
                coord=(row['task'],row['seed'],row['rep'])
                label=name if name=='scale' else name+'/'+cfg['variant']
                assert label not in grid[key][coord]
                grid[key][coord][label]=row
    assert len(source)==60 and len(grid)==32
    out={}
    for key,group in sorted(grid.items()):
        cifar=key.startswith('cifar/')
        tasks=4 if cifar else 1
        assert len(group)==tasks*9
        hl=key.endswith('/hl')
        names=set(next(iter(group.values())))
        for runs in group.values():
            assert set(runs)==names
            for split in ('support','query'):
                assert len({r[split]['ids_hash'] for r in runs.values()})==1
            for p in ('batch','steps','tau','addr_lr','route_lr','seed','rep','W','L','M','K'):
                assert len({r['config'][p] for r in runs.values()})==1
            for label in names:
                if label.startswith('headless/'):
                    assert runs[label]['library_hash']==runs[label.replace('headless','direct_rms')]['library_hash']
        acc={name:np.array([group[k][name]['acc']*100 for k in sorted(group)]).reshape(tasks,3,3)
             for name in sorted(names)}
        comparisons=[]
        if cifar and '64x8' not in key:
            comparisons.append(('direct_rms/own','scale'))
            if not hl:
                comparisons.append(('direct_rms/shared','scale'))
        result={'accuracy':{k:float(v.mean()) for k,v in acc.items()}}
        if hl:
            cfg=next(iter(group.values()))['headless/own']['config']
            result['discrete_cost']={n:count(cfg,n) for n in (1,16,100)}
            for variant in ('own','cycled','rms','random_bank','rms_defs','random_defs'):
                comparisons.append(('headless/'+variant,'direct_rms/'+variant))
                if variant!='own':
                    comparisons.append(('headless/own','headless/'+variant))
        result['contrasts']={a+' minus '+b:interval(acc[a]-acc[b]) for a,b in comparisons}
        out[key]=result
    return dict(source_s=sum(source.values()),source_steps=1000*len(source),cells=out)


if __name__=='__main__':
    if '--audit' in sys.argv:
        print(json.dumps(summarize(),indent=1))
    else:
        for name,q in plan().items():
            assert all(j['phase'] in ('source','val') for j in q)
            assert len(q)==len({j['id'] for j in q})
            raw=(json.dumps(q,indent=1)+'\n').encode()
            Path(name+'.json').write_bytes(raw)
            print(name,len(q),sum(j['steps'] for j in q),hashlib.sha256(raw).hexdigest())
