"""Independent hash and paired-count audit for the optional direct queue."""
import argparse
from collections import defaultdict
import itertools
import json
from pathlib import Path

if __package__:
    from . import final_audit, recount, stats
else:
    import final_audit, recount, stats


def coordinate(c,task):
    return c['dataset'],c['W'],c['L'],c['method'],task,c['seed'],c['rep']


def expected():
    for ds in ('cifar','mnist','fashion'):
        shapes = [(128,8),(128,16),(256,8),(256,16)] if ds=='cifar' else [(64,8)]
        tasks = (16,17,18,19) if ds=='cifar' else (-1,)
        for (w,l),m,t,s,r in itertools.product(shapes,stats.METHODS,tasks,range(200,205),range(3)):
            yield ds,w,l,m,t,s,r


def verify(root):
    check = recount.check
    direct = root/'direct'
    manifest = json.loads((final_audit.DOCS/'splits-v2.json').read_bytes())
    official = json.loads((final_audit.DOCS/'splits-test.json').read_bytes())
    check(recount.sha((direct/'direct.json').read_bytes())==
          'e2bf1dc7f38ee656b0cef36f3d12d5ffb335485e7aacbf3585d341e8df1eda0e','direct grid file')
    actual = list(recount.read_jobs(direct))
    recap = recount.verify_counts(actual,official=True)
    check(recap['jobs']==630 and recap['adapt_steps']==126000,'job count')
    recount.verify_splits(actual,manifest,official)
    stored = {}
    for m,s in itertools.product(stats.METHODS,range(200,205)):
        name = f'main_cifar_{m}_{s}'
        original = (root/'main'/'libraries'/(name+'.json')).read_bytes()
        copy = (direct/'libraries'/(name+'.json')).read_bytes()
        check(original==copy,'bank file '+name)
        stored[name] = json.loads(copy)
    baseline = {}
    for queue in ('wide','domains'):
        for r in recount.read_jobs(root/queue):
            if r['phase']!='test' or r['seed']>=205 or r['shot'] not in (20,50):
                continue
            key = coordinate(r['config'],r['task'])
            check(key not in baseline,'duplicate baseline key')
            baseline[key] = r
    check(set(baseline)==set(expected()),'unpaired baselines')
    by_mode = {k:{} for k in ('own','shared')}
    for r in actual:
        c = r['config']
        key = coordinate(c,r['task'])
        paired = baseline[key]
        mode = c['family'].split('_')[1]
        m = r['method'] if mode=='own' else 'hl'
        expected_name = f"main_cifar_{m}_{r['seed']}"
        check(c['source']==expected_name,'source identity')
        final_audit.check_library(r,stored)
        common = ('dataset','method','tasks','shot','seed','rep','W','L','K','M','C','batch',
                  'steps','lr','tau','route_lr','addr_lr','train_head','map_seeds','common_init')
        check(all(c.get(k)==paired['config'].get(k) for k in common),'hyperparameters')
        check(all(r[a]['ids_hash']==paired[a]['ids_hash'] for a in ('support','query')),'sample IDs')
        check(key not in by_mode[mode],'duplicate direct key')
        by_mode[mode][key] = r
    check(set(by_mode['own'])==set(baseline),'incomplete own')
    check(set(by_mode['shared'])=={k for k in baseline if k[3]!='hl'},'incomplete shared')
    comparisons = defaultdict(list)
    for key,ref in baseline.items():
        own = by_mode['own'][key]
        shared = by_mode['shared'].get(key,own)
        label = '/'.join(map(str,key[:4]))
        for tag,z in [('ref',ref),('own',own),('shared',shared)]:
            comparisons[label].append(dict(z,method=tag))
    report = {}
    for k,rows in sorted(comparisons.items()):
        levels,cube = stats.cube(rows,['ref','own','shared'])
        report[k] = dict(levels=levels,reference=float(cube[...,0].mean()),own=float(cube[...,1].mean()),
                         shared=float(cube[...,2].mean()),own_minus_reference=stats.interval(cube[...,1]-cube[...,0]),
                         shared_minus_own=None if k.endswith('/hl') else stats.interval(cube[...,2]-cube[...,1]))
    return dict(files_verified=len(stored),actual_rows=len(actual),groups=report)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('operator',type=Path)
    args = p.parse_args()
    print(json.dumps(verify(args.operator),sort_keys=True,indent=2))
