"""Check all four q01 arms independently by integer counts and paired map identities."""
import json
from pathlib import Path
import sys
from itertools import product

import numpy as np
from audit_splits import manifest, require
from stats_results import collect, MAIN


def coverage(root, results):
    tasks=manifest()['tasks']
    shared=0
    rows={}
    for t,b,r in product(('c10','c11'),range(5),range(3)):
        x={}
        for m,label in MAIN.items():
            basename=f"{m}_{t}_100_{b}_{r}"
            qfile=root/'q01'/(basename+'.json')
            job=json.loads(qfile.read_bytes())
            with np.load(qfile.with_suffix('.npz')) as data:
                logits=data['logits']
                correct=0
                for index, row in enumerate(logits):
                    expected=index//100
                    if max(range(5),key=lambda i:row[i])==expected:
                        correct+=1
                require(correct==job['correct'],basename)
                require(data['example_id'].tolist()==sum(tasks[t]['confirm'],[]),t)
                if b>=3:
                    pilot=root/'a27'/f'static_modal_{t}_100_0_{r}.npz'
                    with np.load(pilot) as p:
                        require(np.array_equal(data['support_id'],p['support_id']),'new bank support mismatch')
                        require(not np.intersect1d(p['example_id'],data['example_id']).size,'new bank query overlap')
                x[label]=correct
            if b<3:
                folder='b11' if m.startswith('local') else 'a27'
                reference=basename if folder=='b11' else basename.replace('_c','_modal_c')
                previous=json.loads((root/folder/(reference+'.json')).read_bytes())
                for field in ('map_sha','head_sha','sampled_sha','aug_sha'):
                    require(job[field]==previous[field],f"{basename} {field} replay")
                require(previous['split']=='validation' and previous['n']==750,'reference split')
                with np.load(qfile.with_suffix('.npz')) as q,np.load(root/folder/(reference+'.npz')) as p:
                    require(np.array_equal(q['support_id'],p['support_id']),'support drift')
                    require(not np.intersect1d(p['example_id'],q['example_id']).size,'query leakage')
                    require(np.array_equal(q['route_history'],p['route_history']),'trajectory drift')
                shared+=1
        rows[t,b,r]=x
    require(shared==72,'shared cells')
    def summary(selected):
        n=len(selected)*500
        counts={label:sum(rows[k][label] for k in selected) for label in MAIN.values()}
        sx,sy,lx,ly=[counts[label] for label in ('spatial_static','spatial_growth','local_static','local_growth')]
        effects=dict(growth_spatial=sy-sx, growth_local=ly-lx, space_base=sx-lx,
                     space_growing=sy-ly, interaction=(sy-sx)-(ly-lx))
        return dict(jobs=4*len(selected),seeds=sorted({k[1] for k in selected}),n_per_method=n,
                    correct=counts,hard_pct={m:value*100/n for m,value in counts.items()},
                    effects_pp={k:v*100/n for k,v in effects.items()})
    all_rows=summary(rows)
    for label,v in all_rows['correct'].items():
        require(v==results['methods'][label]['correct'],label)
    for label,v in all_rows['effects_pp'].items():
        require(abs(v-results['effects'][label]['mean'])<1e-10,label)
    return dict(unique_queries=1000,shared_maps=shared,paired_supports=len(rows)*4,all=all_rows,
                reused_seeds=summary([k for k in rows if k[1]<3]),
                new_seeds=summary([k for k in rows if k[1]>=3]))


if __name__=='__main__':
    root=Path(sys.argv[1])
    results=collect(root,confirm=True)
    results['integer_audit']=coverage(root,results)
    print(json.dumps(results,indent=2,sort_keys=True,allow_nan=False))
