"""Compare two identical frequency trials in a single numeric mode."""
import json,sys
import numpy as np
from pathlib import Path

def compare(root):
    out={}
    for pattern in ['s_freq{}','freq{}_c10_100_0_0','freq{}_c11_100_0_0']:
        files=[root/pattern.format(i) for i in (0,1)]
        a,b=[json.loads(p.with_suffix('.json').read_bytes()) for p in files]
        row={k:a[k]==b[k] for k in ('sampled_sha','aug_sha','head_sha','final_sha','map_sha','logits_sha') if k in a}
        row['seconds']=[a['fit_s'],b['fit_s']]
        if 'lineage' in a:
            row['factory']=[{k:x[k]==y[k] for k in ('before_sha','after_sha','before','after','cuda_rng')}
                             for x,y in zip(a['lineage'],b['lineage'])]
            row['rng_preserved']=all(g['cuda_rng'][0]==g['cuda_rng'][1] for r in (a,b) for g in r['lineage'])
        else:
            row['ce']=[a['ce'],b['ce']]
            p,q=[np.load(f.with_suffix('.npz')) for f in files]
            row['changed']=int((p['pred']!=q['pred']).sum())
            row['max_logit_abs']=float(np.abs(p['logits']-q['logits']).max())
        out[pattern]=row
    return out

if __name__=='__main__':
    print(json.dumps({p:compare(Path(p)) for p in sys.argv[1:]}))
