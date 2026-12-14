"""Check that a different held-out query did not change optimization."""
import json
from pathlib import Path
import numpy as np


def check(root):
    methods=('static','frequency','local_static','local_frequency')
    comparisons=[]
    for file in sorted((root/'q01').glob('*.json')):
        record=json.loads(file.read_bytes())
        assert record['method'] in methods and record['split']=='confirm'
        if record['bank']>=3:
            continue
        tag=record['method']
        old='b11' if tag.startswith('local_') else 'p10'
        old_file=(root/old/file.name.replace(tag+'_',tag+'_modal_',1)) if old=='p10' else root/old/file.name
        row=json.loads(old_file.read_bytes())
        assert row['split']=='validation'
        keys=('head_sha','map_sha','sampled_sha','aug_sha','train_loss','train_acc','level_change')
        checks={k:row[k]==record[k] for k in keys}
        with np.load(file.with_suffix('.npz')) as x, np.load(old_file.with_suffix('.npz')) as y:
            for k in ('support_id','route_history'):
                checks[k]=np.array_equal(x[k],y[k])
            checks['disjoint']=np.intersect1d(x['example_id'],y['example_id']).size==0
        comparisons.append(dict(job=file.stem,original=str(old_file.relative_to(root)),checks=checks))
    assert len(comparisons)==72
    return comparisons


if __name__=='__main__':
    rows=check(Path('.'))
    Path('q01.optimization.json').write_text(json.dumps(rows,indent=2))
    failures=[r['job'] for r in rows if not all(r['checks'].values())]
    assert not failures,failures
    print('72 paired optimization records agree on disjoint queries')
