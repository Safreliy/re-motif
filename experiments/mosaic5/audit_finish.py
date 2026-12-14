"""End-to-end equality checks on a combined tree, including all 60 official plans."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json

from audit_splits import DOC, ROOT, require
from audit_release import verify_freeze
from audit_stages import audit as schedule
from audit_full import full
from audit_controls import audit as controls
from audit_proxy import check as proxy
from stats_results import collect


def read(path):
    return json.loads(path.read_bytes())


def audit(runs,inventory=False):
    seal = read(DOC/'audit_open.json')
    verify_freeze(seal['freeze'])
    scheduled = schedule(runs)
    plans = read(DOC/'audit_plans.json')['plans']
    require(set(plans)==set(read(runs/'stages.json')), 'plan coverage')
    actual = {}
    jobs_by_group,pred_by_group=Counter(),Counter()
    encountered=set()
    for name in read(runs/'stages.json'):
        plan_path = runs/(name+'.plan')
        digest = sha256(plan_path.read_bytes()).hexdigest()
        require(digest==plans[name]['sha256'], name)
        jobs = read(plan_path)['jobs']
        ids = {j['id'] for j in jobs}
        require(len(ids)==len(jobs)==plans[name]['jobs'], name)
        jsons = {p.stem for p in (runs/name).glob('*.json')}
        arrays = {p.stem for p in (runs/name).glob('*.npz')}
        require(ids==arrays==jsons, 'missing or extra output '+name)
        cases = Counter('c10' if j['task']=='c10all' else 'c100' for j in jobs)
        n = 500*cases['c100']+10000*cases['c10']
        for j in jobs:
            key=(j['task'], j['bank'], j['support'], j['k'], j['method'])
            require(key not in encountered,'repeated global key')
            encountered.add(key)
            meta=read(runs/name/(j['id']+'.json'))
            require(all(meta[k]==v for k,v in j.items()), 'changed plan fields')
            require(meta['npz_sha']==sha256((runs/name/(j['id']+'.npz')).read_bytes()).hexdigest(),'NPZ digest')
            tag=('C10' if j['task']=='c10all' else 'C100')+('_full' if not j['k'] else '_K'+str(j['k']))
            jobs_by_group[tag]+=1
            pred_by_group[tag]+=meta['n']
        actual[name]=dict(plan_sha256=digest, jobs=len(ids), by_domain=cases,
                          predictions=n, missing=0, duplicates=0)
    expected=read(DOC/'audit_stages.json')
    require(scheduled==expected, 'schedule changed')
    require(sum(v['predictions'] for v in actual.values())==scheduled['total_predictions'], 'prediction inventory')
    require(jobs_by_group==expected['jobs'] and pred_by_group==expected['predictions'],'actual counts')
    if inventory:
        return dict(freeze=seal['freeze'], plans=len(actual), jobs=jobs_by_group, predictions=pred_by_group,
                    total_unique_keys=len(encountered), total_predictions=sum(pred_by_group.values()),
                    missing=0, duplicates=0)
    data=collect(runs,DOC/'test.json',seal['freeze'])
    require(data['main']==read(DOC/'stats_main.json'), 'K100')
    require(data['extra']==read(DOC/'stats_extra.json'), 'extra')
    require(full(runs,True)==read(DOC/'audit_full.json'), 'full')
    free={f'K{k}' if k else 'full':controls(runs,k) for k in (100,20,500,0)}
    require(free==read(DOC/'audit_free.json'), 'control metadata')
    repeated=proxy(runs)
    require(free.keys()==repeated.keys(), 'proxy scope')
    def close(a,b):
        if isinstance(a,dict):
            return a.keys()==b.keys() and all(close(v,b[k]) for k,v in a.items())
        if isinstance(a,float):
            return abs(a-b)<1e-8
        return a==b
    require(close(free,repeated), 'proxy mismatch')
    return dict(freeze=seal['freeze'], plans=actual, total_jobs=data['audit']['jobs'],
                total_predictions=data['audit']['predictions'], by_group=expected['jobs'],
                by_group_predictions=expected['predictions'], matched_tables=['stats_main.json',
                'stats_extra.json','audit_full.json','audit_free.json'])


if __name__=='__main__':
    from argparse import ArgumentParser
    p=ArgumentParser()
    p.add_argument('runs',type=Path,nargs='?',default=ROOT/'experiments/mosaic5/runs')
    p.add_argument('--inventory',action='store_true')
    args=p.parse_args()
    print(json.dumps(audit(args.runs,args.inventory),indent=2,sort_keys=True,allow_nan=False))
