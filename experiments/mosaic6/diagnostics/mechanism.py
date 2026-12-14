"""Recount component evidence and interventions without the trainer or torch."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from .metrics import routes


def verify_calls(d):
    if not d['full']:
        raise ValueError('expected full component probes')
    task,defs,config = d['task'],d['defs'],d['config']
    groups = config['width']//config['group']
    n = config['levels']*groups
    if len(d['routes'])!=n or len(d['calls'])!=2*n:
        raise ValueError('wrong number of nested calls')
    usage = routes(config,defs,{task:{'map':d['routes']}})[task]
    if usage!=d['usage']:
        raise ValueError('incorrect use counts')
    expected = {}
    for i,q in enumerate(d['routes']):
        level,slot = divmod(i,groups)
        expected[level,slot,'q'] = q
        expected[level,slot,'p'] = defs[q]['left']
    for row in d['calls']:
        key = (row['level'],row['slot'],row['port'])
        if expected.pop(key,None)!=row['type']:
            raise ValueError('wrong type at slot')
        for field in ('affine','jacobian','max_gap','norm','vjp_norm','bias_norm'):
            if not np.isfinite(row[field]) or row[field]<0:
                raise ValueError('nonfinite or negative value')
    ports = 'apq' if d['version']==1 else 'aupvq'
    levels = {(i,k) for k in ports for i in range(config['levels'])}
    for row in d['activations']:
        key = row['level'],row['port']
        if key not in levels or row['channels']!=config['width']:
            raise ValueError('missing activations')
        levels.remove(key)
        if row['n']!=row['channels']*row['side']**2*len(d['labels']):
            raise ValueError('wrong activation denominator')
    if levels:
        raise ValueError('missing activation level')
    expected = {(int(t),op) for t in usage['by_id'] if defs[int(t)]['kind'] in ('Q','P')
                for op in ('identity','ancestor','zero')}
    for e in d['effects']:
        t = e['type']
        key = t,e['operation']
        if key not in expected or (e['kind'],e['born'])!=(defs[t]['kind'],defs[t]['born']):
            raise ValueError('unexpected or duplicate intervention')
        expected.remove(key)
        if not (e['n']==len(d['labels']) and 0<=e['lost']<=e['correct']<=e['n'] and
                0<=e['gained']<=e['n']-e['correct'] and e['lost']+e['gained']<=e['flips']<=e['n']):
            raise ValueError('inconsistent flips')
        if abs(e['damage_pp']-100*(e['lost']-e['gained'])/e['n'])>1e-8:
            raise ValueError('wrong intervention sign')
    if expected:
        raise ValueError('missing interventions')


def crosscheck(d,row,predictions,query):
    """Check that the operator used the expected checkpoint and stratified query IDs."""
    if not (d['task']==row['task'] and d['sha256']==row['pt_sha'] and
            d['path'].replace(chr(92),'/')==row['name']+'.pt'):
        raise ValueError('mismatched model')
    task = d['task']
    n = 10 if task=='c10all' else 5
    all_ids,y = query
    pick = np.arange(len(y)).reshape(n,-1)[:,:10].T.ravel()
    if d['ids']!=np.asarray(all_ids)[pick].tolist() or d['labels']!=np.asarray(y)[pick].tolist():
        raise ValueError('wrong held-out query IDs')
    z = np.array(d['logits'])
    if z.shape!=(10*n,n) or not np.isfinite(z).all():
        raise ValueError('invalid probe logits')
    return int((predictions[row['name']][-1,pick]!=z.argmax(1)).sum())


def distribution(xs):
    a = np.asarray(xs,dtype=float)
    q = np.quantile(a,[0,.1,.5,.9,1])
    return dict(n=len(a),mean=float(a.mean()),**dict(zip(('min','q10','median','q90','max'),q.tolist())))


def effects(rows):
    damage = [r['damage_pp'] for r in rows]
    return dict(n=len(rows),lost=sum(e['lost'] for e in rows),gained=sum(e['gained'] for e in rows),
                flips=sum(e['flips'] for e in rows),trials=sum(e['n'] for e in rows),
                worse=sum(v>0 for v in damage),same=sum(v==0 for v in damage),
                better=sum(v<0 for v in damage),delta_ce=float(np.mean([r['delta_ce'] for r in rows])),
                mean_pp=float(np.mean(damage)))


def summarize(jobs):
    """Summaries condition on this fixed panel, without pseudoreplicated CIs."""
    if not jobs or len(set(d['config']['inner'] for d in jobs))!=1:
        raise ValueError('need one non-empty architecture group')
    calls = defaultdict(list)
    acts = defaultdict(list)
    ablations = defaultdict(list)
    rows = []
    for d in jobs:
        verify_calls(d)
        for r in d['calls']:
            calls[r['port']].append(r)
        for r in d['activations']:
            acts[r['port']].append(r)
        for e in d['effects']:
            if e['born']=='source':
                group = e['kind']+'_source'
            else:
                group = e['kind']+('_new' if e['born']==d['task'] else '_inherited')
            ablations[group,e['operation']].append(e)
        valid = [r for r in d['effects'] if r['born']!='source' and r['born']!=d['task']]
        for e in valid:
            t = e['type']
            rows.append(dict(path=d['path'],task=d['task'],address_count=d['usage']['by_id'][str(t)]['count'],**e))
    summary = dict(models=len(jobs),calls={},signals={},effects={},transferred=rows)
    for port,block in calls.items():
        summary['calls'][port] = {k:distribution([r[k] for r in block])
            for k in ('affine','jacobian','bias_norm','max_gap','vjp_norm')}
    for port,block in acts.items():
        n = sum(r['n'] for r in block)
        mu = sum(r['mean']*r['n'] for r in block)/n
        sd = (sum(r['n']*(r['std']**2+(r['mean']-mu)**2) for r in block)/n)**.5
        summary['signals'][port] = dict(n=n,mean=mu,std=sd,
            negative=sum(r['negative']*r['n'] for r in block)/n,
            channels=sum(r['channels'] for r in block),
            constant=sum(r['constant'] for r in block),
            insensitive=sum(r['insensitive'] for r in block))
    summary['paths'] = {k:sum(d['usage']['paths'][k] for d in jobs) for k in ('0','1','2')}
    summary['addresses'] = sum(d['usage']['slots'] for d in jobs)
    summary['distinct'] = distribution([d['usage']['distinct'] for d in jobs])
    summary['entropy'] = distribution([d['usage']['entropy'] for d in jobs])
    summary['interpreter'] = dict(max_abs=max(d['interpreter']['max_abs'] for d in jobs),
                                  flips=sum(d['interpreter']['flips'] for d in jobs),
                                  grouped_max_abs=max(d['interpreter'].get('grouped_max_abs',0) for d in jobs))
    for (g,op),block in sorted(ablations.items()):
        summary['effects'].setdefault(g,{})[op] = effects(block)
    return summary


def by_architecture(jobs):
    groups = defaultdict(list)
    for job in jobs:
        groups[job['config']['inner']].append(job)
    return {k:summarize(v) for k,v in sorted(groups.items())}


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('jobs',type=Path)
    args = parser.parse_args()
    result = by_architecture(json.loads(args.jobs.read_bytes())['jobs'])
    print(json.dumps(result,allow_nan=False,sort_keys=True,indent=2))
