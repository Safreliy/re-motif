"""Measure total cost, estimate the split only for verified paired first stages."""
import sys,json
from pathlib import Path
import numpy as np


def estimate(root,free_name):
    stage=free_name[:4]
    assert free_name[4]=='v'
    partner=root/(stage+'m'+free_name[5])
    keys=('source','task','k','bank','support','head_sha','map_sha','sampled_sha','aug_sha',
          'steps','epochs','finish','aug','contiguous')
    for p in sorted((root/free_name).glob('free_*.json')):
        row=json.loads(p.read_bytes())
        q=partner/p.name.replace('free_','frequency_',1)
        ref=json.loads(q.read_bytes())
        differences=[k for k in keys if row[k]!=ref[k]]
        with np.load(p.with_suffix('.npz')) as x,np.load(q.with_suffix('.npz')) as y:
            for k in ('support_id','example_id','route_history'):
                if not np.array_equal(x[k],y[k]):
                    differences.append(k)
        assert row['images']==(row['steps']+row['extra'])*128
        estimate1=None if differences else ref['fit_s']
        estimate2=None if differences else row['fit_s']-estimate1
        yield dict(plan=free_name,id=row['id'],paired=ref['id'],mismatch=differences,
                   total_fit_s=row['fit_s'],total_s=row['seconds'],steps=[row['steps'],row['extra']],
                   presentations=[row['steps']*128,row['extra']*128],
                   estimated_stage1_s=estimate1,estimated_stage2_s=estimate2)


if __name__=='__main__':
    root=Path(sys.argv[1])
    results=[r for plan in sorted(root.glob('t???v?.done')) for r in estimate(root,plan.stem)]
    assert len(results)==len(list(root.glob('t???v?/free_*.json')))>0
    print(json.dumps(results,indent=1))
