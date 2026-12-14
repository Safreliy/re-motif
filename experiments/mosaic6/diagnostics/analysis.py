"""Derive report data from independently verified trajectories and prediction streams."""
from collections import defaultdict
from pathlib import Path
import json
import numpy as np

from .errors import compare, summarize, transfer_pairs
from .resources import chain_cost
from .mechanism import by_architecture, crosscheck


def close(x,y,name,tol=1e-7):
    if not np.allclose(x,y,rtol=0,atol=tol):
        raise ValueError(f'disagreement in {name}')


def method(row):
    return ('L' if row['inner']=='identity' else 'N')+('R' if row['mode']=='reset' else 'C')


def costs(rows, sequences, external, audit=None):
    first = rows[0]
    if len({(r['mode'],r['inner'],r['k'],r['method'],r['batch'],r['probe'],tuple(r['steps']))
            for r in rows})!=1:
        raise ValueError('heterogeneous cost panel')
    out = chain_cost(rows,sequences,reset=first['mode']=='reset',external=external)
    out.update(probe_steps=first['probe'],batch=first['batch'],steps=first['steps'][-1])
    if audit:
        close([p['retained_bytes'] for p in out['position']],audit['bytes_position'],'storage')
        close(out['fit_s'],audit['curve'][-1]['seconds'],'adaptation costs')
        close(np.mean([r['accuracy'][0] for r in rows]),audit['probe'],'probe')
        close(np.mean([r['accuracy'][-1] for r in rows]),audit['adapt'],'after adaptation')
    return out


def primary(rows, predictions, audit, external=False):
    """Logical sequences each have equal weight, reset jobs are physically cached."""
    seqs = audit['sequences']
    valid_orders = audit['orders']
    expected = set(audit['seeds'])
    if valid_orders!=list(range(len(seqs))):
        raise ValueError('expected initial order block')
    by_method = defaultdict(list)
    seen = set()
    for r in rows:
        if (r['phase']!=audit['phase'] or r['k']!=audit['k'] or r['method']!=audit['method']
                or (r['task']=='c10all')!=external or r['seed'] not in expected):
            raise ValueError('incorrect report panel')
        if r['name'] in seen:
            raise ValueError('duplicated result')
        seen.add(r['name'])
        by_method[method(r)].append(r)
    result = dict(costs={},confusion={},switches={})
    for m in ('LR','LC','NR','NC'):
        block = by_method[m]
        if {r['seed'] for r in block}!=expected:
            raise ValueError(f'incomplete {m}')
        result['costs'][m] = costs(block,seqs,external,audit['methods'][m])
        if predictions is not None:
            result['confusion'][m] = summarize(block,predictions)
    if predictions is not None:
        for family in ('L','N'):
            pairs = transfer_pairs(by_method[family+'R'],by_method[family+'C'])
            switches = compare(pairs,predictions)
            for phase in ('probe','adapt'):
                a = switches['all'][phase]
                effect = 'transfer_'+('probe_' if phase=='probe' else '')+family
                close((a['gained']-a['lost'])*100/a['n'],audit['effects'][effect]['mean'],effect)
            result['switches'][family] = switches
    return result


def panel(jobs, rows, predictions, queries):
    """Join a 19-model probe plan to scores. Keep other datasets separate."""
    use = defaultdict(list)
    checks = []
    seen = set()
    for job in jobs:
        r = rows[job['path'].replace(chr(92),'/')[:-3]]
        m = method(r)
        ext = r['task']=='c10all'
        if r['phase']!='test' or r['k']!=20 or r['seed']!=0 or r['order'] not in (0,-1):
            raise ValueError('wrong trace assignment')
        if r['mode']=='reset' and r['task']!='c19':
            raise ValueError('wrong reset task')
        key = m,8 if m.endswith('R') else r['pos']
        if key in seen:
            raise ValueError('duplicate trace')
        seen.add(key)
        flips = crosscheck(job,r,predictions,queries[r['task']])
        checks.append(dict(model=r['name'],task=r['task'],method=m,flips=flips,n=len(job['ids'])))
        use['external' if ext else ('reset' if m.endswith('R') else 'cum')].append(job)
    expected = {('LR',8),('NR',8),('NC',9)}|{(m,i) for m in ('LC','NC') for i in range(1,9)}
    if seen!=expected:
        raise ValueError('missing traces')
    return dict(checks=checks,**{k:by_architecture(v) for k,v in use.items()})


def development(samples, jobs, score):
    """Small local verification for the two-task development phase."""
    from .errors import read_rows, read_predictions
    r = read_rows([score])
    predictions = read_predictions(r,[samples])
    result = primary(list(r.values()),predictions,jobs)
    return result


def trace_order(records):
    def priority(row):
        d = row['model']['defs'][row['focus']['root']]
        current = row['task']
        cum = len(row['model']['tasks'])>2
        n = row['model']['config']['inner']!='identity'
        inherited = d['born'] not in ('source',current)
        return (not (cum and n and current!='c10all'),
                not inherited, current!='c19' if not inherited else False, current)
    return sorted(records,key=priority)
