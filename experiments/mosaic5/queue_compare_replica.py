"""Compare a whole independent training block, retaining every mismatch."""
from pathlib import Path
import json,sys,hashlib
import numpy as np

def load(p):
    return json.loads(p.read_bytes())


def compare(root,name):
    plan=load(root/(name+'.plan'))
    marker=load(root/(name+'.done'))
    assert marker['code']==0 and marker['sha256']==hashlib.sha256((root/(name+'.plan')).read_bytes()).hexdigest()
    references=load(root/'reference-signatures.json')
    base=root/('b50' if name.startswith('r0') else 't100m'+name[-1])
    rows=[]
    for job in plan['replicate']:
        key=job['id']
        original=load(base/(key+'.json'))
        current=load(root/name/(key+'.json'))
        expected=references[key]
        assert original['pt_sha']==expected['pt_sha']
        checks={k:current[k]==v for k,v in expected.items()}
        for k in ('sampled_sha','aug_sha','head_sha','map_sha','images'):
            checks[k]=original[k]==current[k]
        if job['method']=='source':
            def strip(items,field):
                return [{k:v for k,v in d.items() if k!=field} for d in items]
            checks['history']=strip(original['history'],'time')==strip(current['history'],'time')
            checks['lineage']=strip(original['lineage'],'seconds')==strip(current['lineage'],'seconds')
        else:
            with np.load(base/(key+'.npz')) as z:
                for field,member in [('route_history_sha','route_history'),('support_sha','support_id')]:
                    checks[field]=current[field]==hashlib.sha256(z[member].tobytes()).hexdigest()
            checks['source_sha']=current['source_sha']==load(root/'b50.lock.json')[original['source']]
            checks['train_loss']=current['train_loss']==original['train_loss']
        rows.append(dict(id=key,checks=checks,mismatches=[k for k,v in checks.items() if not v]))
    return dict(plan=name,jobs=len(rows),wall_s=marker['end']-marker['start'],
                mismatch_count=sum(bool(row['mismatches']) for row in rows),rows=rows)


if __name__=='__main__':
    root=Path(sys.argv[1])
    for name in sys.argv[2:]:
        result=compare(root,name)
        (root/(name+'.compare.json')).write_text(json.dumps(result,indent=1))
        print(name,result['jobs'],result['wall_s'],result['mismatch_count'])
