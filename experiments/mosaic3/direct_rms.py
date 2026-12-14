"""Validation-only bank and definition controls for cross-shape adaptation."""
import gzip
import hashlib
import json
from pathlib import Path
import sys

from confirm_gpu import MAIN, ROOT, adapt, selected


def jobs():
    cfg = selected()
    for seed in range(100,103):
        for ds,w,l in [('cifar',w,l) for w in (64,128,256) for l in (8,16)]+[
                       ('mnist',64,8),('fashion',64,8)]:
            shape = f'{w}x{l}'
            for m in MAIN:
                variants = ['own','rms','random_bank']
                if m!='hl':
                    variants.append('shared')
                if m[0]=='h':
                    variants.extend(['rms_defs','random_defs','cycled'])
                for variant in variants:
                    src = f"v08_cifar_{m if variant=='own' else 'hl'}_{seed}"
                    method = m if variant in ('own','shared') else variant
                    conf = dict(cfg,W=w,L=l,hier=m[0]=='h',route='fixed' if m[1]=='f' else 'learned',
                                cell=m,variant=variant)
                    if method=='random_bank':
                        conf['scale']=.5
                    family = f'rms_{shape}_{m}_{variant}'
                    for j in adapt(family,conf,seed,method,src,[20 if ds=='cifar' else 50],
                                   3,domain=ds,phase='val'):
                        j.update(export=False)
                        yield j


def audit():
    import numpy as np
    from stats import interval
    folder = ROOT/'direct_rms'
    groups = {}
    expected = {j['id']:j for j in jobs()}
    for f in (folder/'libraries').glob('*.json'):
        assert f.read_bytes()==(ROOT/'val2'/'libraries'/f.name).read_bytes()
    with gzip.open(folder/'logs.jsonl.gz') as stream:
        for row in map(json.loads,stream):
            cfg=row['config']
            assert all(cfg[k]==v for k,v in expected[cfg['id']].items())
            assert row['phase']=='val' and row['library_hash']
            key = f"{row['dataset']}/{cfg['W']}x{cfg['L']}/{cfg['cell']}"
            coord = row['task'],row['seed'],row['rep']
            cell = groups.setdefault(key,{}).setdefault(coord,{})
            assert cfg['variant'] not in cell
            cell[cfg['variant']]=row
    results={}
    for key,grid in sorted(groups.items()):
        levels=4 if key.startswith('cifar/') else 1
        assert len(grid)==9*levels
        for cell in grid.values():
            if key.endswith('/hl'):
                cell['shared']=cell['own']
            for part in ('query','support'):
                assert len({r[part]['ids_hash'] for r in cell.values()})==1
        x={v:np.array([grid[k][v]['acc']*100 for k in sorted(grid)]).reshape(levels,3,3)
           for v in sorted(next(iter(grid.values())))}
        results[key]=dict(pct={v:float(value.mean()) for v,value in x.items()},
                          shared_minus={v:interval(x['shared']-x[v]) for v in x if v!='shared'})
    assert len(results)==32
    return results


if __name__=='__main__':
    if '--audit' in sys.argv:
        print(json.dumps(audit(),indent=1))
    else:
        q=list(jobs())
        assert len(q)==len({r['id'] for r in q})
        raw=(json.dumps(q,indent=1)+'\n').encode()
        Path('direct_rms.json').write_bytes(raw)
        print(len(q),sum(r['steps'] for r in q),hashlib.sha256(raw).hexdigest())
