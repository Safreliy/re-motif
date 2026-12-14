"""Small-perturbation pairs. The primary unit is a task x bank x support, not an image."""
from pathlib import Path
import statistics,json,sys
import numpy as np

def report(root):
    records={}
    for f in root.glob('*.json'):
        r=json.loads(f.read_bytes())
        key=(r['task'],r['bank'],r['support'],r['method'].split('_')[0])
        records.setdefault(key,{}).setdefault(r['neighborhood'],{})[r['probe']]=r
    assert len(records)==36
    out={}
    for key,group in records.items():
        rows=[r for pair in group.values() for r in pair.values()]
        assert len(rows)==8
        assert all(len({r[k] for r in rows})==1 for k in ['sampled_sha','head_sha','source'])
        for mode,pair in group.items():
            a,b=pair[False],pair[True]
            with np.load(root/(a['id']+'.npz')) as p,np.load(root/(b['id']+'.npz')) as q:
                assert all(np.array_equal(p[k],q[k]) for k in ['support_id','example_id','y'])
                changed=float((p['pred']!=q['pred']).mean())
            out.setdefault(mode,[]).append(dict(acc=a['acc'],probe=b['acc'],flip=changed,
                map_changed=float(a['map_sha']!=b['map_sha']),changed=a['changed'],
                train=a['support_eval']['acc'],distance=statistics.mean(a['search']['distance']),
                last_sigma_shift=a['support_eval']['moments'][-1][0]-a['initial_moments'][-1][0]))
    return {mode:{k:statistics.mean(x[k] for x in rows) for k in rows[0]} for mode,rows in out.items()}

if __name__=='__main__':
    print(json.dumps(report(Path(sys.argv[1])),indent=1))
