"""Recount completed batched RTX jobs from raw logs, separate from time estimates."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

if __package__:
    from . import recount, verify_queues
else:
    import recount, verify_queues

check = recount.check
FAMILIES = dict(frozen=verify_queues.QUEUES,
    validation=('val1','recheck','val2','val3','tune','check_controls'),
    pilot=('pilot/p0b','pilot/p1','smoke'),
    additional=('direct','direct_rms','scale','headless','discrete_val','idx_bank'))


def actual(folder):
    rows = list(recount.read_jobs(folder))
    report = recount.verify_counts(rows,official=True)
    counts = Counter(jobs=report['jobs'],rows=report['rows'],source=report.get('source_steps',0),
                     adapt=report.get('adapt_steps',0),task_steps=sum(r['steps'] for r in rows))
    counts['steps'] = counts['source']+counts['adapt']
    counts['source_jobs'] = len({r['config']['id'] for r in rows if r['config'].get('pretrain')})
    counts['adapt_jobs'] = counts['jobs']-counts['source_jobs']
    for r in rows:
        if not r['config'].get('pretrain'):
            counts['test_predictions' if r['phase']=='test' else 'validation_predictions'] += r['n']
    if (folder/'logs.jsonl.gz').exists():
        meta = json.loads((folder/'summary.json').read_bytes())
        check(all(meta[k]==counts[k] for k in ('jobs','steps','task_steps')),folder.name)
        check(meta['records']==len(rows),'records')
        check(meta['sha256']==recount.sha(gzip.decompress((folder/'logs.jsonl.gz').read_bytes())),'SHA')
    periods = [json.loads(p.read_bytes()) for p in folder.glob('*.monitor.json')]
    counts['elapsed_s'] = sum(x['end']-x['start'] for x in periods)
    counts['train_s'] = sum({r['config']['id']:r['train_s'] for r in rows}.values())
    return counts


def profiling(root):
    blocks = {}
    for m in ('ff','fl','hf','hl'):
        r = json.loads((root/'profile'/(m+'.json')).read_bytes())
        steps = r['profile']['steps']
        for size in (1,3,5):
            block = r[str(size)]
            check([x['rep'] for x in block['rows']]==list(range(5)),'profile repetitions')
            check(block['steps']==((5+size-1)//size)*200,'profile batch count')
            steps += block['steps']
        blocks[m] = steps
    return blocks


def count(root):
    by_queue = {}
    by_family = {}
    for family,queues in FAMILIES.items():
        for name in queues:
            by_queue[name] = actual(root/name)
        by_family[family] = sum((by_queue[name] for name in queues),Counter())
    return dict(by_queue=by_queue,by_family=by_family,profile_steps=profiling(root),
                total_queues=sum(by_family.values(),Counter()))


def technical(root):
    import numpy as np
    docs = root.parent
    with gzip.open(docs/'cross-shape/probe-gpu.json.gz','rt') as f:
        probe = json.load(f)
    modes = ('host_split','host_fused','native_fused')
    check(probe['device']=='cuda' and all(len(probe[m]['trace'])==200 for m in modes),'probe')
    traces = sum(len(probe[m]['trace']) for m in modes)
    with np.load(docs/'shared-start/gpu.npz',allow_pickle=False) as f:
        modes = ('native','host_only','shared_split','shared_fused')
        for m in modes:
            check(f[m+'_pred'].shape==(4,500) and f[m+'_addr'].shape==(4,8,64),'shared start')
    raw = {r['id']:r for r in recount.read_jobs(root/'controls') if r['method']=='head'}
    jobs = {}
    for r in recount.read_jobs(root/'heads.jsonl.gz'):
        ref = raw.pop(r['id'])
        check(r['pred_hash']==ref['pred_hash'] and r['match'],'head replay')
        jobs[ref['config']['id']] = ref['steps']
    check(not raw and len(jobs)==100,'head group count')
    return dict(device_probe=traces,shared_start=len(modes)*200,head_replay=sum(jobs.values()))


def reconcile(root, counts):
    official = json.loads((root/'ledger.json').read_bytes())
    names = json.loads((root/'confirm01.plan.json').read_bytes())['queues']
    check(set(names)==set(FAMILIES['frozen']),'frozen section')
    check(official['queues'].keys()==counts['by_queue'].keys(),'archive coverage')
    aliases = dict(jobs='groups',rows='rows',steps='steps',source='source_steps',task_steps='task_steps')
    for name,raw in counts['by_queue'].items():
        publish = official['queues'][name]
        for a,b in aliases.items():
            check(raw.get(a,0)==publish[b],name+'/'+b)
        for k in ('elapsed_s','train_s'):
            check(abs(raw[k]-publish[k])<1e-5,name+'/'+k)
        if name in names:
            check(recount.sha((root/name/(name+'.json')).read_bytes())==names[name],name+' plan')
    for name,sections in [('frozen',['frozen']),('pilot_validation',['validation','pilot']),
                          ('extensions',['additional'])]:
        expected = official['sections'][name]
        check(set(expected['names'])=={q for s in sections for q in FAMILIES[s]},name)
        for a,b in aliases.items():
            check(sum(counts['by_family'][s].get(a,0) for s in sections)==expected[b],name+'/'+b)
    for k,v in aliases.items():
        check(counts['total_queues'][k]==official['total'][v],v)
    aux = technical(root)
    extra = {'profile_'+m:v for m,v in counts['profile_steps'].items()}
    extra.update(device_probe=aux['device_probe'],shared_start=aux['shared_start'],heads=aux['head_replay'])
    additional_tasks = {k:4*(60+15*200) for k in extra if k.startswith('profile_')}
    additional_tasks.update({k:4*v for k,v in extra.items() if k not in additional_tasks})
    for k,v in extra.items():
        check(official['extra_work'][k]==dict(steps=v,task_steps=additional_tasks[k]),'technical '+k)
    check(set(extra)|{'p0_aborted'}==set(official['extra_work']),'technical coverage')
    recorded = official['extra_work']['p0_aborted']
    check(recorded==dict(steps=600,task_steps=600),'operator record for p0')
    counts['technical'] = aux
    counts['by_operator_only'] = dict(p0_aborted=recorded)
    for k,v in [('steps',extra),('task_steps',additional_tasks)]:
        confirmed = counts['total_queues'][k]+sum(v.values())
        counts['excluding_p0_'+k] = confirmed
        check(confirmed+recorded[k]==official['known_minimum'][k],k)
    counts['including_reported_p0'] = official['known_minimum']
    initial = json.loads((root/'val3/val3.initial.monitor.json').read_bytes())
    check(not initial['complete'],'unexpectedly finished initial validation')
    resume = json.loads((root/'val3/resume.json').read_bytes())
    plan = json.loads((root/'val3/val3.json').read_bytes())
    n = resume['initial']['groups']
    check(initial['job']==plan[n-1]['id']==resume['initial']['last'],'last completed batch')
    check(resume['repeated_complete_groups']==0 and n+resume['resumed']['groups']==len(plan),'resume')
    steps = {r['config']['id']:r['steps'] for r in recount.read_jobs(root/'val3')}
    for name,jobs in [('initial',plan[:n]),('resumed',plan[n:])]:
        check(sum(steps[j['id']] for j in jobs)==resume[name]['steps'],name)
    counts['unobserved_val3'] = dict(last_completed=initial['job'],next_job=plan[n]['id'],
                                     next_job_steps=steps[plan[n]['id']],unknown_partial_steps=None)
    return counts


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('operator',type=Path)
    p.add_argument('--counts-only',action='store_true')
    a = p.parse_args()
    result = count(a.operator)
    if not a.counts_only:
        reconcile(a.operator,result)
    print(json.dumps(result,indent=2,sort_keys=True))
