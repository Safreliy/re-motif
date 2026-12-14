"""Descriptive K100 paired differences for the nine prespecified controls."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from stats import contrast
from stats_results import CONTROLS, MAIN, TARGETS
from audit_splits import require


def compare(root, ref):
    cells = defaultdict(lambda:defaultdict(dict))
    shared = {}
    for p in sorted(root.glob('t100[mbv][0-4]/*.npz')):
        j = json.loads(p.with_suffix('.json').read_bytes())
        k = j['task'], j['bank'], j['support']
        domain = 'c10' if k[0]=='c10all' else 'c100'
        require(k[0] in (*TARGETS,'c10all') and j['k']==100 and j['split']=='test', k)
        with np.load(p) as z:
            ids = tuple(z[f].tolist() for f in ('support_id','example_id','y'))
            require(shared.setdefault(k,ids)==ids, 'unpaired rows')
            hit = z['logits'].argmax(1)==z['y']
        method = MAIN.get(j['method'],j['method'])
        group = cells[domain][method]
        require(k not in group, 'repeated model')
        group[k] = 100*int(hit.sum())/len(hit)
    out = {}
    for d, n in [('c100',120),('c10',15)]:
        group = cells[d]
        require(set(group)==set(MAIN.values()) | CONTROLS,d)
        for m, rows in group.items():
            mean = ref[d]['methods'][m]['mean']
            require(len(rows)==n and abs(np.mean(list(rows.values()))-mean)<1e-10,m)
        out[d] = {}
        for alt in sorted(CONTROLS):
            out[d][alt] = {}
            for main in ('spatial_static','spatial_growth'):
                effect = contrast(group,{main:1,alt:-1})
                require(not effect['unpaired'] and effect['cells']==n, 'incomplete controls')
                out[d][alt][main] = {f:effect[f] for f in ('mean','ci95','cells')}
    return dict(scope='descriptive only', direction='spatial minus control, percentage points',
                intervals='unadjusted paired 95%',results=out)


if __name__=='__main__':
    print(json.dumps(compare(Path(sys.argv[1]),json.loads(Path(sys.argv[2]).read_bytes())),indent=2))
