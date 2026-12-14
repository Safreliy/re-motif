"""Post-freeze validation probe only. No official test inputs."""
import json
from hashlib import sha256
from pathlib import Path
import argparse
import numpy as np
from audit_grid import load_grid, paired, require, KEYS, BRANCHES
from audit_local import bank, verify_map
from audit_splits import MANIFEST_SHA


def checked_maps(root, plan):
    grid = load_grid(root, plan)
    rows = {}
    with np.load(root/(plan+'.hard.npz')) as archive:
        for group in grid.values():
            for cell in group.values():
                job = cell['job']
                ids = archive[job['id']]
                require(ids.dtype==np.uint8 and ids.shape==(6,64,4), 'address layout')
                spec = bank(root/job['source'])
                hard = dict(spec,tasks=1,ids=ids.tolist())
                require(sha256(json.dumps(hard,sort_keys=True).encode()).hexdigest()==job['map_sha'], 'hard hash')
                if job.get('finish'):
                    verify_map(cell,spec)
                rows[job['id']] = (cell,ids)
        require(len(archive.files)==len(rows), 'extra addresses')
    return rows


def audit(root, preview):
    plan = json.loads((root/'p12.plan').read_bytes())
    require(plan['deterministic'] and plan['splits']==MANIFEST_SHA, 'protocol')
    clean = {**checked_maps(root,'a22'), **checked_maps(root,'p10')}
    noisy = {} if preview else checked_maps(root,'p12')
    if not preview:
        original=(root/'p12.original').read_bytes()
        failure=json.loads((root/'p12.first_failure').read_bytes())
        require(failure['code']==1 and failure['sha256']==sha256(original).hexdigest(),'failure record')
        require(plan==dict(json.loads(original),entry='telemetry_window_stats.py'),'changed p12 jobs')
        lines=(root/'p12.first_log').read_text().splitlines()
        first=[line.split()[0] for line in lines if line and line.split()[0] in clean]
        require(len(first)==len(set(first))==72,'first attempt coverage')
        for uid,(cell,_) in noisy.items():
            row=cell['job']
            original_phase=uid in first
            require(original_phase==(row['end']<=failure['end']),'phase')
            require(original_phase==uid.startswith(('static_st_','frequency_st_','static_fixed_','frequency_fixed_')),uid)
            recorded=row['search']
            require(recorded['choices']==(1 if row.get('fixed') else recorded['ports']),uid)

    require(len(clean)==len(plan['jobs'])==144, 'size')
    expected = {j['id']:j for j in plan['jobs']}
    require(set(expected)==set(clean) and (preview or set(expected)==set(noisy)), 'paired ids')
    modes = ('st','last','modal','fixed')
    metrics = {}
    for mode in modes:
        groups = {}
        for branch in BRANCHES:
            acc = np.zeros(6,dtype=np.int64)
            for task,b,r in KEYS:
                name = f'{branch}_{mode}_{task}_100_{b}_{r}'
                row = expected[name]
                x,ids = clean[name]
                require(row['probe'] and row['neighborhood']=='full', 'inactive intervention')
                require(row['spatial'] and row['steps']==160 and row['split']=='validation', 'plan')
                for field,value in row.items():
                    if field not in ('neighborhood','probe'):
                        require(x['job'].get(field)==value, (name,field))
                if preview:
                    continue
                y,alt = noisy[name]
                require(all(y['job'][f]==v for f,v in row.items()), 'plan drift')
                paired(x,y)
                changed = int((ids!=alt).sum())
                if mode=='fixed':
                    require(changed==0, 'fixed route drift')
                acc += [x['count'], y['count'], (x['pred']!=y['pred']).sum(),
                        changed, int(changed>0), int(np.any(x['pred']!=y['pred']))]
            groups[branch] = acc
        if not preview:
            groups['all'] = sum(groups.values())
            metrics[mode] = {}
            for key,counts in groups.items():
                n = len(KEYS)*(2 if key=='all' else 1)
                raw = dict(zip(('correct','noisy_correct','flips','changed_ids','maps_changed',
                                'pairs_with_flips'),counts.tolist()))
                metrics[mode][key] = dict(raw,pairs=n,queries=n*750,slots=n*1536,
                    d=raw['flips']/(n*750),delta_pp=(raw['noisy_correct']-raw['correct'])*100/(n*750))
    out = dict(validation_only=True, registration='5fe3c04f', clean_maps=len(clean),
               noisy_maps=len(noisy),preview=preview)
    if not preview:
        st,last,modal,fixed = [metrics[m]['all']['flips'] for m in modes]
        out.update(modes=metrics, supported=st>0 and 4*modal<=3*st and modal<last,
                   relative_drop=None if not st else 1-modal/st)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--preview',action='store_true')
    args=p.parse_args()
    print(json.dumps(audit(args.root,args.preview),indent=2))
