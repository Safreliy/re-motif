"""Check strict parity and stable reruns under two transfer execution layouts."""
from pathlib import Path
import statistics
import numpy as np
import json,sys

def compare(root):
    rows=[json.loads(f.read_bytes()) for f in root.glob('*.json')]
    table={}
    for r in rows:
        method=r['method']
        if method.endswith('-1'):
            continue
        if root.name=='p05':
            arch=method.split('_')[0]
            rep=int(method[-1])
            fast=r['contiguous']
        else:
            arch=method.rsplit('_',1)[0]
            rep=0
            fast=r['capture']
        key=(arch,r['task'],r['support'])
        table.setdefault(key,{}).setdefault(rep,{})[fast]=r
    results=[]
    for key,replicates in sorted(table.items()):
        assert len(replicates)==(3 if root.name=='p05' else 1)
        for rep,pair in replicates.items():
            a,b=pair[False],pair[True]
            assert all(a[k]==b[k] for k in ('head_sha','sampled_sha','aug_sha','source'))
            with np.load(root/(a['id']+'.npz')) as p,np.load(root/(b['id']+'.npz')) as q:
                assert all(np.array_equal(p[k],q[k]) for k in ('support_id','example_id','y'))
                results.append(dict(key=key,rep=rep,speedup=a['fit_s']/b['fit_s'],
                    seconds=[a['fit_s'],b['fit_s']],acc=[a['acc'],b['acc']],
                    delta=b['acc']-a['acc'],logit_abs=float(np.max(np.abs(p['logits']-q['logits']))),
                    changed=int((p['pred']!=q['pred']).sum()),maps_equal=a['map_sha']==b['map_sha'],
                    repeat=[all(pair[mode][k]==replicates[0][mode][k] for k in ('logits_sha','map_sha')) for mode in (False,True)]))
    return dict(n=len(table),timed_pairs=len(results),speedup=statistics.median(r['speedup'] for r in results),
                mean_delta=statistics.mean(r['delta'] for r in results),
                max_logit_abs=max(r['logit_abs'] for r in results),changed=sum(r['changed'] for r in results if r['rep']==0),
                maps_changed=sum(not r['maps_equal'] for r in results if r['rep']==0),
                stable=all(all(r['repeat']) for r in results),details=results)

if __name__=='__main__':
    print(json.dumps(compare(Path(sys.argv[1])),allow_nan=False))
