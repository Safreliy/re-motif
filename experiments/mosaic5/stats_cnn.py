"""Descriptive paired CNN-augmentation contrasts using the same images across K."""
import json
from pathlib import Path
from collections import defaultdict
import sys
import numpy as np
from stats import contrast
from audit_splits import require
from stats_results import EXACT, TARGETS, MAIN


def compare(root, ref, k, domain, exact=False):
    tasks = EXACT if exact else TARGETS if domain=='c100' else ('c10all',)
    cells = defaultdict(dict)
    for task in tasks:
        for b in range(5):
            for r in range(3 if k else 1):
                ids = None
                for m,stage in [('static','m'),('frequency','m'),('cnn_aug','b')]:
                    path = root/f't{k:03d}{stage}{b}'/f'{m}_{task}_{k}_{b}_{r}.npz'
                    with np.load(path) as z:
                        cur = [z[x] for x in ('example_id','support_id','y')]
                        if ids is None:
                            ids = cur
                        require(all(np.array_equal(i,j) for i,j in zip(cur,ids)), path)
                        c = int((z['logits'].argmax(1)==cur[2]).sum())
                    cells[MAIN.get(m,m)][task,b,r] = 100*c/len(cur[2])
    for method,x in cells.items():
        require(abs(np.mean(list(x.values()))-ref['methods'][method]['mean'])<1e-9,method)
    out={}
    for key in ('spatial_static','spatial_growth'):
        e=contrast(cells,{key:1,'cnn_aug':-1})
        require(e['rectangle'] and not e['unpaired'],'incomplete block')
        out[key]={f:e[f] for f in ('mean','ci95','cells','per_task')}
    return out


def audit(root,folder):
    stats=json.loads((folder/'stats_extra.json').read_bytes())
    stats['K100']=json.loads((folder/'stats_main.json').read_bytes())
    result={}
    for name in ('K20','K100','K500','full'):
        for domain,ref in stats[name].items():
            if 'cnn_aug' not in ref['methods']:
                continue
            exact = name=='K500' and domain=='c100'
            k = 0 if name=='full' or exact else int(name[1:])
            result.setdefault(name,{})[domain]=compare(root,ref,k,domain,exact)
    return dict(scope='descriptive, shared test images across K',direction='V minus CNN augmented, pp',
                intervals='paired unadjusted 95%',K500_c100='subset of full',results=result)


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1]),Path(sys.argv[2])),indent=2,sort_keys=True))
