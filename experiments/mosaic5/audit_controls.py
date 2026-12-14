"""Audit measurement boundaries for paired controls from sealed job records."""
import argparse
from collections import Counter
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from audit_splits import require
from audit_stages import digest


def timing(ref,free,same_timer,arrays=()):
    keys=('map_sha','sampled_sha','aug_sha','head_sha')
    reasons=[k for k in keys if not ref.get(k) or free.get(k)!=ref.get(k)]
    reasons.extend(arrays)
    if not same_timer or not ref.get('fit_s') or not free.get('fit_s'):
        reasons.append('timer')
    return dict(steps=ref['steps'],total=free['fit_s'],excluded=reasons,
                proxy=None if reasons else ref['fit_s'])


def summarize(rows):
    used=[x for x in rows if not x['excluded']]
    excluded=Counter(r for row in rows for r in row['excluded'])
    steps=rows[0]['steps']
    require(all(x['steps']==steps for x in rows),'mixed stage lengths')
    total=sum(x['total'] for x in rows)
    out=dict(n=len(rows),matched=len(used),excluded=len(rows)-len(used),reasons=dict(excluded),
             measured=dict(steps_per_stage=steps,examples_per_stage=steps*128,free_total_s=total,
                           matched_free_total_s=sum(x['total'] for x in used)),
             estimated=None)
    if used:
        residuals=[x['total']-x['proxy'] for x in used]
        out['estimated']=dict(stage1_proxy_frequency_s=sum(x['proxy'] for x in used),
                              stage2_residual_s=sum(residuals),
                              negative_residuals=sum(z<0 for z in residuals))
    return out


def audit(root,k):
    output=defaultdict(list)
    for bank in range(5):
        pairs=defaultdict(dict)
        timers={}
        for stage in 'mvb':
            name=f't{k:03d}{stage}{bank}'
            timers[stage]=json.loads((root/(name+'.env.json')).read_bytes())['files'].get('trainer.py')
            plan=json.loads((root/(name+'.plan')).read_bytes())['jobs']
            stages=json.loads((root/'stages.json').read_bytes())
            require(digest(plan)==stages[name]['sha256'],name)
            for job in plan:
                row=json.loads((root/name/(job['id']+'.json')).read_bytes())
                require(all(row[field]==v for field,v in job.items()),job['id'])
                cell=pairs[row['task'],row['support']]
                require(row['method'] not in cell,'duplicate control')
                cell[row['method']]=row
        for (task,r),cells in pairs.items():
            require(len(cells)==13,'missing control')
            ds='c10' if task=='c10all' else 'c100'
            main=cells['frequency']
            free=cells['free']
            for m in ('free','fixed','randomize','discrete'):
                row=cells[m]
                for field in ('source','counts','steps','n'):
                    require(row[field]==main[field],row['id']+' '+field)
                require(row['images']==128*row['steps']*(2 if m=='free' else 1),'examples')
                if m in ('fixed','randomize'):
                    for field in ('sampled_sha','aug_sha'):
                        require(row[field]==main[field],row['id']+' '+field)
                elif m=='discrete':
                    require(row['immutable'] and not row['aug'],'discrete')
            require(cells['fixed']['changed']==0,'fixed map changed')
            require(free['extra']==main['steps'],'untying steps')
            same=bool(timers['m']) and timers['m']==timers['v']
            for m in ('iv_static','iv_grow'):
                row=cells[m]
                require(row['images']==33*sum(main['counts']),'IV support coverage')
                require(row['iv']['winner']==int(np.argmax(row['iv']['correct'])),'IV selection')
            for m in ('cnn','cnn_aug'):
                require(cells[m]['images']==400*128,'CNN coverage')
            if k==0:
                def order(m):
                    job=cells[m]
                    d='m' if m=='frequency' else 'b' if m.startswith('cnn') else 'v'
                    with np.load(root/f't000{d}{bank}'/(job['id']+'.npz')) as z:
                        return z['sampled_id'].ravel()
                order_v=order('frequency')
                for m in ('free','fixed','randomize','discrete'):
                    require(np.array_equal(order(m),order_v),m+' support order')
                seq=order('cnn')
                require(np.array_equal(seq,order('cnn_aug')),'CNN pairing')
                n=min(len(seq),len(order_v))
                require(np.array_equal(seq[:n],order_v[:n]),'full schedule prefix')
            original=root/f't{k:03d}m{bank}'/(main['id']+'.npz')
            adapted=root/f't{k:03d}v{bank}'/(free['id']+'.npz')
            with np.load(original) as old,np.load(adapted) as new:
                arrays=[f for f in ('support_id','example_id','route_history')
                        if not np.array_equal(old[f],new[f])]
            output[ds].append(timing(main,free,same,arrays))
    return {ds:summarize(rows) for ds,rows in output.items()}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--k',type=int,nargs='+',default=(100,20,500,0))
    args=p.parse_args()
    print(json.dumps({f"K{k}" if k else "full":audit(args.root,k) for k in args.k},indent=2))
