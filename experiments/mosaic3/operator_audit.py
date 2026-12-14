"""Reconcile optimizer and task counts, wall time and SMI samples per completed queue."""
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import statistics
import sys


def reconcile(root):
    summary = root/'summary.json'
    old = json.loads(summary.read_bytes()) if summary.exists() else None
    if old:
        raw = gzip.open(root/'logs.jsonl.gz').read()
        assert hashlib.sha256(raw).hexdigest()==old['sha256']
        rows = [json.loads(l) for l in raw.splitlines()]
    else:
        rows = [json.loads(p.read_bytes()) for p in sorted((root/'logs').glob('*.json'))]
    assert rows and len({r['id'] for r in rows})==len(rows)
    grouped = defaultdict(list)
    for r in rows:
        grouped[r['config']['id']].append(r)
    if old:
        jobs = json.loads((root/(root.name+'.json')).read_bytes())
        assert set(grouped)=={j['id'] for j in jobs}
    for group in grouped.values():
        first = group[0]
        assert len(group)==first['batch_tasks']
        assert sorted(r['task'] for r in group)==sorted(first['config']['tasks'])
        assert all(r['steps']==first['steps'] and r['train_s']==first['train_s'] for r in group)
        assert all(r['stats']['compiled_err']<=1e-4 for r in group)
    batches = [v[0] for v in grouped.values()]
    sessions = sorted((json.loads(p.read_bytes()) for p in root.glob('*.monitor.json')),
                      key=lambda x:x['start'])
    assert sessions[-1]['complete']
    assert all(m['end']<=n['start'] for m,n in zip(sessions,sessions[1:]))
    samples = [r for m in sessions for r in m['samples']]
    train = sum(b['train_s'] for b in batches)
    steps = sum(b['steps'] for b in batches)
    elapsed = sum(s['end']-s['start'] for s in sessions)
    result = dict(groups=len(batches),rows=len(rows),steps=steps,
        source_steps=sum(b['steps'] for b in batches if b['config'].get('pretrain')),
        task_steps=sum(b['steps']*b['batch_tasks'] for b in batches),
        train_s=train,elapsed_s=elapsed,steps_per_s=steps/train,
        peak_mb=max(b['peak_mb'] for b in batches),
        first=sessions[0]['start'],last=sessions[-1]['end'],
        pid=[m['pid'] for m in sessions],samples=len(samples),
        mean_util=statistics.mean(r[1] for r in samples) if samples else None,
        peak_monitor_mib=max((r[2] for r in samples),default=None))
    if (root/'coverage.json').exists():
        recovery = json.loads((root/'coverage.json').read_bytes())
        extra = json.loads((root/'smi-recovery.json').read_bytes())
        result.update(samples=recovery['n'],mean_util=recovery['observed_util_percent'],
                      coverage=recovery['coverage'],observed_s=recovery['observed_s'],
                      peak_monitor_mib=max(r[2] for r in samples+extra
                                           if result['first']<=r[0]<=result['last']))
    if old:
        assert old['steps']==steps and old['task_steps']==result['task_steps']
        assert abs(old['train_s']-train)<.001 and abs(old['elapsed']-elapsed)<.001
    assert train<=elapsed
    return result


def ledger(root):
    runs = {p.parent.relative_to(root).as_posix():reconcile(p.parent)
            for p in sorted(root.rglob('*.monitor.json')) if p.parent.name!='profile'
            and '.initial.' not in p.name}
    order = sorted(runs,key=lambda k:runs[k]['first'])
    assert all(runs[i]['last']<=runs[j]['first'] for i,j in zip(order,order[1:]))
    total = {k:sum(r[k] for r in runs.values()) for k in
             ('groups','rows','steps','source_steps','task_steps','train_s','elapsed_s','samples')}
    result = dict(total=total,queues={k:runs[k] for k in order})
    frozen = root/'confirm01.plan.json'
    if not frozen.exists():
        return result
    names = json.loads(frozen.read_bytes())['queues']
    for key,sha in names.items():
        assert hashlib.sha256((root/key/(key+'.json')).read_bytes()).hexdigest()==sha
    assert len(names)==12
    sections = defaultdict(list)
    for name in order:
        kind = 'frozen' if name in names else (
            'pilot_validation' if runs[name]['last']<=runs['main']['first'] else 'extensions')
        sections[kind].append(name)
    result['sections'] = {k:dict(names=items,**{q:sum(runs[item][q] for item in items)
                            for q in total}) for k,items in sections.items()}
    assert result['sections']['frozen']['steps']==2258000
    technical = {}
    for m in ['ff','fl','hf','hl']:
        stats = json.loads((root/'profile'/(m+'.json')).read_bytes())
        prof_steps = stats['profile']['steps']
        steps = prof_steps + sum(stats[k]['steps'] for k in ('1','3','5'))
        # Three orders of five supports, plus an event profile of one support, T4.
        technical['profile_'+m] = dict(steps=steps,task_steps=(prof_steps+3*5*200)*4)
    # p0 and the two diagnostics are counted from the reported loops, outside queues.
    technical.update(p0_aborted=dict(steps=600,task_steps=600),
                     device_probe=dict(steps=600,task_steps=2400),
                     shared_start=dict(steps=800,task_steps=3200))
    with gzip.open(root/'heads.jsonl.gz') as f:
        heads = {r['id']:r for r in map(json.loads,f)}
    with gzip.open(root/'controls'/'logs.jsonl.gz') as f:
        baseline = [r for r in map(json.loads,f) if r['phase']=='test' and
                    r['method']=='head' and r['shot']==20]
    assert len(heads)==len(baseline)==400
    for r in baseline:
        assert heads[r['id']]['match'] and heads[r['id']]['pred_hash']==r['pred_hash']
    technical['heads']=dict(steps=sum({r['config']['id']:r['steps'] for r in baseline}.values()),
                             task_steps=sum(r['steps'] for r in baseline))
    result['extra_work']=technical
    result['known_minimum']={k:total[k]+sum(r[k] for r in technical.values())
                             for k in ('steps','task_steps')}
    result['unknown_steps']='val3 interrupted group, if partially executed'
    return result


if __name__=='__main__':
    folder = (Path(sys.argv[1]) if len(sys.argv)>1 else
              Path(__file__).resolve().parents[2]/'docs'/'mosaic3'/'operator')
    print(json.dumps(ledger(folder),indent=1))
