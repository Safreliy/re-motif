"""python -m analysis.ledger runs output_dir. Only completed runs and dev."""
import csv
import json
import sys
from math import exp
from statistics import mean, stdev
from pathlib import Path
from .budget import account, match, interaction


def architecture(variant, params):
    name = variant.split(':')[-1]
    width = 512 if name.startswith('narrow') else 576 if name.startswith('c_') else 1024
    ffn = 36*576*1024 if name.split('_')[:2] in (['c','private'], ['c','clone']) else 18874368
    extra = params - 73425920 + 18874368 - ffn
    local = extra if name.endswith(('_pre', '_post', '_const')) else 0
    projected = extra-local
    if projected % (12*1024):
        raise ValueError((variant, params))
    row = account(params,[width]*12,projected,local)
    return dict(width=width, **row, packed_elements=0 if width != 1024 else row['ffn_expanded'])


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def load(path):
    a, r = read(path/'args.json'), read(path/'result.json')
    if [a[k] for k in ('d','layers','heads','context','batch','hidden','dev_docs')] != [1024,12,16,512,16,3072,0]:
        raise ValueError(path)
    variant = r['variant']
    model = architecture(variant,r['params'])
    logs = [json.loads(line) for line in (path/'metrics.jsonl').read_text().splitlines()]
    seconds = {l['step']: l['seconds'] for l in logs}
    dev = {int(p.stem[4:]):read(p) for p in path.glob('dev_[0-9]*.json')}
    dev[r['step']] = r['dev']
    seconds[r['step']] = r['seconds']
    curve = []
    for step, obs in sorted(dev.items()):
        if obs['tokens'] != r['dev']['tokens'] or step>r['step']:
            raise ValueError(path)
        curve.append(dict(step=step,tokens=step*8192,seconds=seconds.get(step),
                          flops=model['train_flop']*step*8192,nll=obs['nll_sum']/obs['tokens']))
    row = dict(run=path.name,variant=variant,seed=r['seed'],lr=a['lr'],steps=a['steps'],
               seconds_target=a.get('seconds') or 0,**curve[-1],**model,
               wall_seconds=r.get('wall_seconds'),budget_met=r.get('budget_met',True),
               peak_bytes=max(l['peak_bytes'] for l in logs))
    key = (row['seed'],row['steps'],row['lr'],row['seconds_target'],
           json.dumps(r['files'],sort_keys=True),r['dev']['tokens'])
    return key,row,curve


def compare(group):
    if 'narrow' not in group:
        return
    a, base = group['narrow']
    for v, (b, candidate) in group.items():
        if v=='narrow':
            continue
        for axis in ('tokens','seconds','flops'):
            x,y = ([(p[axis],p['nll']) for p in c if p[axis] is not None] for c in (base,candidate))
            if not x or not y or max(x[0][0],y[0][0])>min(x[-1][0],y[-1][0]):
                continue
            yield dict(base=a['run'],candidate=b['run'],axis=axis,**match(x,y))


def contrasts(group):
    matrix = 'bank:matrix'
    cases = [('gate','narrow','bank:narrow_gate',matrix,matrix+'_gate')]
    for code in group:
        if code.startswith('tying:c_') and code.count('_')==2:
            c,mode = code.rsplit('_',1)
            cases.append((mode,matrix,'modulation:b_'+mode,c,code))
            if c not in ('tying:c_clone','tying:c_private'):
                cases.append(('clone_'+mode,'tying:c_clone','tying:c_clone_'+mode,c,code))
                if mode == 'group':
                    cases.append(('clone_group_vs_layer','tying:c_clone_layer',
                                  'tying:c_clone_group',c+'_layer',code))
                    cases.append(('matrix_group_vs_layer','modulation:b_layer',
                                  'modulation:b_group',c+'_layer',code))
    for mode,*names in cases:
        if all(v in group for v in names):
            rows = [group[v][0] for v in names]
            if len({r['tokens'] for r in rows})==1:
                yield dict(mode=mode, runs='|'.join(r['run'] for r in rows),
                           **interaction(*(r['nll'] for r in rows)))


def rank(group):
    """Require complete preregistered panel before proposing a joint run."""
    bs = ['modulation:b_'+m for m in ('layer','group','const','pre','post')]
    cs = ['tying:c_'+m for m in ('u','g','d','gu','gd','ud','gud')]
    if any(v not in group for v in bs+cs+['bank:matrix']):
        return
    def order(names):
        return sorted((group[v][0]['nll'],v) for v in names if group[v][0]['within_1pct'])
    b, c = order(bs), order(cs)
    if not b or not c:
        return
    joint = c[0][1]+'_'+b[0][1].split('_')[-1]
    for arm, rows in [('B',b),('C',c)]:
        for i,(nll,v) in enumerate(rows,1):
            yield dict(arm=arm, rank=i, run=group[v][0]['run'], variant=v, nll=nll, joint=joint)


def primary(groups, candidate='bank:matrix_gate'):
    selected = {}
    for key,g in groups.items():
        seed = key[0]
        if key[1:4] != (8192,.00075,0) or seed not in (170701,170702,170703):
            continue
        if 'narrow' not in g or candidate not in g:
            continue
        if seed in selected:
            raise ValueError("ambiguous primary")
        selected[seed] = (key[4:], {v:g[v] for v in ('narrow',candidate)})
    if not selected or (candidate=='bank:matrix_gate' and len(selected) != 3):
        return
    if len({d for d,g in selected.values()}) != 1:
        raise ValueError("different datasets")
    for axis in ('tokens','seconds','flops'):
        changes, optimistic = [], []
        for seed in sorted(selected):
            g = selected[seed][1]
            row, = [r for r in compare(g) if r['axis']==axis]
            changes.append(row['candidate_nll'] - row['base_nll'])
            # Best observed bracket endpoint for candidate vs worst for base.
            def bracket(v,prefix):
                return [p['nll'] for p in g[v][1] if p[axis] in
                        (row[prefix+'_lo'], row[prefix+'_hi'])]
            optimistic.append(min(bracket(candidate,'candidate'))-
                              max(bracket('narrow','base')))
        yield dict(axis=axis,mean_delta_nll=mean(changes),sd_delta_nll=stdev(changes) if len(changes)>1 else None,
                   ppl_ratio=exp(mean(changes)),min_ratio=exp(min(changes)),
                   max_ratio=exp(max(changes)),best_endpoint_ratio=exp(mean(optimistic)))


def tuned(groups):
    """Independent LR choice per arm, separate from primary fixed-LR curves."""
    arms = ('narrow','bank:matrix_gate')
    rates = (.0005,.00075,.001)
    grid, paired = [], []
    for data in sorted({k[4:] for k in groups if k[:4]==(170701,1024,.00075,0)}):
        pilots = {lr:groups.get((170701,1024,lr,0)+data,{}) for lr in rates}
        if not all(v in pilots[lr] for v in arms for lr in rates):
            continue
        winners = {}
        chosen = {}
        for v in arms:
            best = min(rates,key=lambda lr:(pilots[lr][v][0]['nll'],lr != .00075,lr))
            winners[v] = best
            for lr in rates:
                r = pilots[lr][v][0]
                grid.append(dict(run=r['run'],variant=v,lr=lr,nll=r['nll'],
                                 ppl=exp(r['nll']),selected=lr==best))
            long = groups.get((170701,8192,best,0)+data,{})
            if v in long:
                chosen[v] = long[v]
        if len(chosen)==2:
            for row in compare(chosen):
                paired.append(dict(seed=170701,base_lr=winners[arms[0]],
                                   candidate_lr=winners[arms[1]],**row))
    return grid,paired


def fixed_time(groups):
    for key,g in groups.items():
        seed,_,lr,target = key[:4]
        if not target or 'narrow' not in g or 'bank:matrix_gate' not in g:
            continue
        a,b = (g[v][0] for v in ('narrow','bank:matrix_gate'))
        if min(a['seconds'],b['seconds']) < target:
            raise ValueError("budget not met")
        yield dict(seed=seed,lr=lr,target=target,base=a['run'],candidate=b['run'],
                   base_s=a['seconds'],candidate_s=b['seconds'],
                   token_ratio=b['tokens']/a['tokens'],flop_ratio=b['flops']/a['flops'],
                   base_ppl=exp(a['nll']),candidate_ppl=exp(b['nll']),
                   ppl_ratio=exp(b['nll']-a['nll']))


def followup(groups):
    """Additional frozen-LR checks requested after the tuned dev result."""
    repeat, timed = [], []
    for key,g in groups.items():
        seed,steps,lr,target,*files = key
        if steps != 8192 or lr != .00075 or 'narrow' not in g:
            continue
        if (seed,target) not in ((170702,0),(170701,420)):
            continue
        other = groups.get((seed,steps,.0005,target,*files),{})
        if 'bank:matrix_gate' not in other:
            continue
        pair = {'narrow':g['narrow'],'bank:matrix_gate':other['bank:matrix_gate']}
        if target:
            for row in fixed_time({key:pair}):
                row.pop('lr')
                timed.append(dict(base_lr=lr,candidate_lr=.0005,**row))
        else:
            repeat.extend(dict(seed=seed,base_lr=lr,candidate_lr=.0005,**row)
                          for row in compare(pair))
    return repeat,timed


def timers(root, ledger):
    worker = root/'worker.jsonl'
    if not worker.exists():
        return
    started, finished = {}, {}
    for line in worker.read_text(encoding='utf-8-sig').splitlines():
        event = json.loads(line)
        if isinstance(event.get('start'),dict):
            started[event['start']['id']] = event['t']
        if 'end' in event and event['end'] in started and event.get('code')==0:
            run = event['end']
            if run in finished:
                raise ValueError(f"ambiguous process {run}")
            finished[run] = event['t']-started.pop(run)
    for row in ledger:
        run = row['run']
        if run in finished:
            yield dict(run=run,train_seconds=row['seconds'],wall_seconds=row['wall_seconds'],
                       process_seconds=finished[run],outside_train=finished[run]-row['seconds'])


def intervals(root, rows):
    """Paired, token-weighted percentile bootstrap of interaction ratios."""
    import numpy as np
    for row in rows:
        ids = row['runs'].split('|')
        runs = [read(root/run/'result.json') for run in ids]
        docs = [r['dev']['docs'] for r in runs]
        signature = [[(d['doc_id'],d['tokens']) for d in arm] for arm in docs]
        if not signature[0] or any(s != signature[0] for s in signature[1:]):
            raise ValueError(ids)
        weights = np.array([d['tokens'] for d in docs[0]])
        sums = np.array([[d['nll_sum'] for d in arm] for arm in docs])
        delta = sums[3]-sums[2]-sums[1]+sums[0]
        if abs(delta.sum()/weights.sum()-row['interaction'])>1e-10:
            raise ValueError('document totals disagree')
        rng = np.random.Generator(np.random.PCG64(170717))
        idx = rng.integers(len(weights),size=(10000,len(weights)))
        values = np.exp(delta[idx].sum(1)/weights[idx].sum(1))
        lo,hi = np.quantile(values,[.025,.975])
        yield dict(seed=runs[0]['seed'],steps=runs[0]['step'],mode=row['mode'],
                   runs=row['runs'],ratio=row['ratio_of_ratios'],lo=lo,hi=hi)


def main(root,out):
    groups, ledger = {}, []
    for path in sorted(root.glob('*/result.json')):
        if not (path.parent/'args.json').exists() or 'dev' not in read(path):
            continue
        key,row,curve = load(path.parent)
        ledger.append(row)
        if not row['budget_met'] or (row['step']!=row['steps'] and not row['seconds_target']):
            continue
        group = groups.setdefault(key,{})
        if row['variant'] in group:
            raise ValueError(f"ambiguous replicate {path}")
        group[row['variant']] = (row,curve)
    effects = [r for g in groups.values() for r in contrasts(g)]
    grid,paired = tuned(groups)
    repeat,timed = followup(groups)
    out.mkdir(parents=True,exist_ok=True)
    for name,rows in [('ledger',ledger),('tuned_repeat_dev',repeat),('tuned_time_dev',timed),('timers',list(timers(root,ledger))),('fixed_time_dev',list(fixed_time(groups))),('lr_grid',grid),('tuned_dev',paired), ('primary_dev',list(primary(groups))),
                      ('ungated_dev',list(primary(groups,'bank:matrix'))),
                      ('ranking',[r for k,g in groups.items() if k[:4]==(170701,1024,.00075,0)
                                  for r in rank(g)]),('matched',[r for g in groups.values() for r in compare(g)]),
                      ('interactions',effects), ('interaction_ci',list(intervals(root,effects)))]:
        with (out/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
            if rows:
                w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
        print(name,len(rows))


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
