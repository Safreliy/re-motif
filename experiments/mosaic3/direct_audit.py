"""Independent NumPy check of library identities and direct transfer contrasts."""
import gzip
import hashlib
import json

import numpy as np
from direct_gpu import ROOT, audit
from stats import interval


def records(queue):
    with gzip.open(ROOT/queue/'logs.jsonl.gz') as stream:
        for line in stream:
            yield json.loads(line)


def tensor_hash(library, hierarchical):
    raw = np.asarray(library['bank'],dtype='<f4').tobytes()
    if hierarchical:
        raw += np.asarray(library['defs'],dtype='<i8').tobytes()
    return hashlib.sha256(raw).hexdigest()


def compare():
    result = audit(ROOT)
    cells = {}
    verified = 0
    libraries = {p.stem:json.loads(p.read_bytes()) for p in (ROOT/'main'/'libraries').glob('*.json')}
    for queue in ('direct','wide','domains'):
        for r in records(queue):
            c = r['config']
            if r['phase']!='test' or r['seed']>=205 or r['rep']>=3 or r['shot'] not in (20,50):
                continue
            key = (r['dataset'],c['W'],c['L'],r['method'])
            coord = (r['task'],r['seed'],r['rep'])
            group = 'matched'
            if queue=='direct':
                group = c['family'].split('_')[1]
                assert r['library_hash']==tensor_hash(libraries[c['source']],r['method'].startswith('h'))
                verified+=1
            target = cells.setdefault(key,{}).setdefault(coord,{})
            assert group not in target
            target[group]=r
    assert len(cells)==24 and verified==7*15*(4*4+2)
    metrics = {}
    for key,rows in sorted(cells.items()):
        values = []
        for coord,variants in sorted(rows.items()):
            if key[-1]=='hl':
                variants['shared']=variants['own']
            assert all(len({r[split]['ids_hash'] for r in variants.values()})==1
                       for split in ('support','query'))
            assert all(len({r['config'][k] for r in variants.values()})==1
                       for k in ('W','L','K','M','steps','seed','rep','batch','lr','tau','route_lr','addr_lr'))
            values.append([variants[mode]['acc']*100 for mode in ('matched','own','shared')])
        tasks = 4 if key[0]=='cifar' else 1
        baseline,own,shared = np.array(values).T.reshape(3,tasks,5,3)
        metrics['/'.join(map(str,key))] = dict(
            matched_pct=float(baseline.mean()),own_pct=float(own.mean()),shared_pct=float(shared.mean()),
            own_minus_matched_pp=interval(own-baseline), shared_minus_own_pp=interval(shared-own))
    result.update(contrasts=metrics,verified_tensor_hashes=verified)
    return result


if __name__=='__main__':
    print(json.dumps(compare(),indent=1))
