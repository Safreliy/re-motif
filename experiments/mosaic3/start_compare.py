"""Numeric and byte-level comparisons of archived validation runs."""
import gzip
import hashlib
import json
from pathlib import Path
import sys
import numpy as np


def sha(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def gap(a,b):
    assert a.shape==b.shape and a.dtype.str==b.dtype.str
    diff = np.abs(a.astype(float)-b.astype(float))
    return dict(shape=list(a.shape),dtype=a.dtype.str,n=a.size,
                different=int(np.count_nonzero(diff)),max=float(diff.max()),
                mean=float(diff.mean()),same_bytes=sha(a)==sha(b))


def analyze(folder):
    cpu,gpu = (dict(np.load(folder/f'{k}.npz',allow_pickle=False)) for k in ('cpu','gpu'))
    assert np.array_equal(cpu['seeds'],gpu['seeds'])
    assert cpu['byteorder']==gpu['byteorder']=='little'
    fields = ('head','bias','route_logits','addr_logits')
    initial = {k:gap(cpu['generated_'+k],gpu['generated_'+k]) for k in fields}
    verified = {}
    for device,r,profile in [('cpu',cpu,'host_split'),('gpu',gpu,'native_fused')]:
        with gzip.open(folder.parent/'cross-shape'/f'probe-{device}.json.gz','rt') as f:
            reference = json.load(f)[profile]
        assert reference['pred']==[sha(z) for z in r['native_pred']]
        for k in fields:
            assert sha(r['generated_'+k])==reference['initial']['weights'][k]
            assert sha(r['native_step_'+k])==reference['trace'][0]['weights'][k]
        verified[device] = True

    def compare(a,u,b,v):
        def same(k):
            return bool(a[u+'_init_'+k]==b[v+'_init_'+k])
        def diff(k):
            return gap(a[u+'_'+k],b[v+'_'+k])
        return dict(same_start={k:same(k) for k in fields+('bank','defs','x','y','q')},
                    step1={k:diff(k) for k in ['logits','loss']+
                           [f+'_'+k for f in ('grad','step') for k in fields]},
                    final={k:diff(k) for k in ('addr','routes','pred')})

    out = {m:compare(cpu,m,gpu,m) for m in ('native','shared_split','shared_fused')}
    out['gpu_init_only'] = compare(gpu,'host_only',gpu,'shared_fused')
    out['gpu_pool_only'] = compare(gpu,'native',gpu,'host_only')
    out['gpu_native_vs_shared'] = compare(gpu,'native',gpu,'shared_fused')
    out['cpu_native_vs_shared'] = compare(cpu,'native',cpu,'shared_split')
    out['gpu_optimizer'] = compare(gpu,'shared_split',gpu,'shared_fused')
    for k in ('shared_split','shared_fused'):
        assert all(out[k]['same_start'].values())
    return dict(seeds=cpu['seeds'].tolist(),torch=[str(x['torch']) for x in (cpu,gpu)],
                verified_against_probe=verified,initial=initial,comparisons=out)


if __name__=='__main__':
    print(json.dumps(analyze(Path(sys.argv[1])),indent=2))
