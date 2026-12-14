"""Exploratory validation-only sensitivity diagnostic. See 5fe3c04f6dcce468."""
import json
from pathlib import Path
import sys
import numpy as np


def summarize(root):
    rows=[]
    with np.load(root/'p12.hard.npz') as probed:
        for plan in ('a22','p10'):
            with np.load(root/(plan+'.hard.npz')) as original:
                for name in original.files:
                    base=root/plan/name
                    test=root/'p12'/name
                    a,b=[json.loads(p.with_suffix('.json').read_bytes()) for p in (base,test)]
                    for k in ('task','bank','support','k','source','head_sha','sampled_sha','aug_sha','method'):
                        assert a[k]==b[k]
                    assert a['split']==b['split']=='validation' and b['probe'] is True
                    assert b['neighborhood']=='full'
                    assert b['task'] in ('c10','c11')
                    with np.load(base.with_suffix('.npz')) as orig,np.load(test.with_suffix('.npz')) as new:
                        for key in ('support_id','example_id','y'):
                            assert np.array_equal(orig[key],new[key])
                        changes=np.flatnonzero(orig['pred']!=new['pred'])
                        ids=new['example_id'][changes].tolist()
                        n=len(new['pred'])
                        assert n==750
                    branch,mode=b['method'].split('_')
                    levels=(original[name]!=probed[name]).sum(axis=(1,2)).tolist()
                    rows.append(dict(id=name,branch=branch,mode=mode,level_changes=levels,
                                     support=b['support'],bank=b['bank'],task=b['task'],n=n,
                                     changed=len(ids),changed_ids=ids,correct_delta=b['correct']-a['correct']))
    assert len(rows)==144
    aggregates={}
    for subset in ('all','static','frequency'):
        groups={}
        for mode in ('fixed','st','last','modal'):
            part=[r for r in rows if r['mode']==mode and subset in ('all',r['branch'])]
            assert len(part)==(36 if subset=='all' else 18)
            n=sum(r['n'] for r in part)
            changes=sum(r['changed'] for r in part)
            levels=np.array([r['level_changes'] for r in part])
            groups[mode]=dict(pairs=len(part),changes=changes,total=n,fraction=changes/n,
                changed_level_count=levels.sum(0).tolist(),changed_level_fraction=(levels.mean(0)/256).tolist(),
                accuracy_delta=sum(r['correct_delta'] for r in part)/n)
        aggregates[subset]=groups
    f=aggregates['all']
    st,modal,last=[f[k]['changes'] for k in ('st','modal','last')]
    return dict(aggregates=aggregates,meets=st>0 and 4*modal<=3*st and modal<last,rows=rows)


if __name__=='__main__':
    print(json.dumps(summarize(Path(sys.argv[1])),indent=1))
