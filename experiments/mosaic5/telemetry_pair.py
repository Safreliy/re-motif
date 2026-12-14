"""Verify paired input digests and holdout sample IDs across research configurations."""
from pathlib import Path
import json,sys,statistics
import numpy as np

def read(folder,name):
    return json.loads((folder/(name+'.json')).read_bytes())

def verify(a,b,keyfields):
    left,right=(json.loads(a.read_bytes()),json.loads(b.read_bytes()))
    assert all(left[k]==right[k] for k in keyfields),(a,b)
    with np.load(a.with_suffix('.npz')) as p,np.load(b.with_suffix('.npz')) as q:
        for k in ('example_id','support_id','y'):
            assert np.array_equal(p[k],q[k])
        return dict(changed=int((p['pred']!=q['pred']).sum()),delta=right['acc']-left['acc'],
                    identical_map=left['map_sha']==right['map_sha'],seconds=right['seconds'])

def compare(runs,plan):
    out={}
    for job in json.loads((runs/(plan+'.plan')).read_bytes())['jobs']:
        name=job['id']
        if job['method']=='source':
            if plan in ('a21','a22'):
                old=read(runs/'a14',name.replace('s_','s_early_',1))
            else:
                old=read(runs/'a15',name.replace('64_','').replace('48_',''))
            new=read(runs/plan,name)
            fields=['sampled_sha','aug_sha']+(['head_sha'] if new['width']==64 else [])
            assert all(old[k]==new[k] for k in fields)
            continue
        if plan in ('a21','a22'):
            olddir='a19'
            oldname=name
        elif plan=='a19':
            oldname='early_'+name.replace('_st_', '_st_aug_').replace('_fixed_','_fixed_aug_')
            olddir='a14'
        else:
            oldname=name.replace('64_','_').replace('48_','_')
            olddir='a15'
        fields=['sampled_sha','aug_sha']+([] if '48_' in name or plan=='a21' else ['head_sha'])
        row=verify(runs/olddir/(oldname+'.json'),runs/plan/(name+'.json'),fields)
        out.setdefault(job['method'],[]).append(row)
    return {m:{k:statistics.mean(r[k] for r in rows) for k in rows[0]} for m,rows in out.items()}

if __name__=='__main__':
    print(json.dumps(compare(Path(sys.argv[1]),sys.argv[2]),indent=1))
