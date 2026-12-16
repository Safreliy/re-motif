"""Match confirmation runs to the actual tuning configs, independent of run names."""
import json
import math
from statistics import fmean, median

if __package__:
    from .paired import MAIN, require, paired
    from .stages import selection
    from .thresholds import thresholds
else:
    from paired import MAIN, require, paired
    from stages import selection
    from thresholds import thresholds


BASES = ('hier_both','flat_both','narrow','wide','tied','two_stage')
ELIGIBLE = ('a_layer_norm','b_mixed','c_slow','c_fixed')


def identity(cfg):
    # Scheduling regime and journal verbosity may differ. Shape, routing, LR,
    # optimizer settings and mini-batch must be unchanged across runs.
    excluded = {'seed','log_every','eval_every','save','wall_s','dev_docs'}
    normalized = {k:v for k,v in cfg.items() if k not in excluded}
    normalized.setdefault('warmup', max(1,cfg['steps']//20))
    return json.dumps(normalized,sort_keys=True)


def tuned_index(dev):
    by_cfg = {}
    by_name = {}
    for name,*_,lr in selection(dev):
        run = dev[f'{name}_197_{lr}']
        key = identity(run['config'])
        require(key not in by_cfg, f'ambiguous LR config {name}')
        by_cfg[key] = name
        by_name[name] = run
    return by_cfg, by_name


def best(by_name):
    if set(ELIGIBLE) <= by_name.keys():
        return min(ELIGIBLE,key=lambda k:(by_name[k]['nll'],by_name[k]['budget']['params'],k))
    return None


def groups(dev, scored=None):
    lookup, selected = tuned_index(dev)
    result = {0:{},48:{}, "large":{}}
    other = []
    for path, run in (dev if scored is None else scored).items():
        if run['seed'] not in MAIN:
            continue
        name = lookup.get(identity(run['config']))
        model = run['config']['model']
        key = run['wall']
        if name and name.startswith('large_'):
            src = name.removeprefix('large_')
            shape = (model.get('d'),run['seq'],model.get('heads'),model.get('hidden'))
            if (key or run['seed'] not in MAIN[:2] or src not in (*BASES[:4],'two_stage',best(selected))
                    or shape != (384,512,6,384 if src=='narrow' else 1152)):
                other.append(path)
                continue
            key = 'large'
        elif not name or key not in (0,48) or run['seq'] != 256 or model.get('d',256) != 256:
            other.append(path)
            continue
        if not run['wall']:
            require(run['tokens'] == 4096*8192, 'main token count')
        members = result[key].setdefault(name.removeprefix('large_'),{})
        require(run['seed'] not in members, f'duplicate {path}')
        require(run['budget']['params'] == selected[name]['budget']['params'], 'capacity mismatch')
        members[run['seed']] = run
    return result, other


def overview(group,seeds=MAIN):
    rows = []
    for name, members in sorted(group.items()):
        runs = list(members.values())
        scores = [f"{members[seed]['ppl']:.2f}" if seed in members else '—' for seed in seeds]
        if set(members) != set(seeds):
            rows.append([name,*scores,*(['—']*4)])
            continue
        avg = math.exp(fmean(r['nll'] for r in runs))
        rows.append([name,*scores,f'{avg:.3f}',f"{median(r['seconds'] for r in runs):.2f}",
                     f"{median(r['speed'] for r in runs)/1e3:.1f}",
                     f"{median(r['tokens'] for r in runs)/1e6:.2f}"])
    return rows


def contrasts(group):
    for name in sorted(group):
        if name in BASES[1:]:
            continue
        for ref in (*BASES,'c_fixed','evo_gradient','evo_random','evo_unchanged'):
            if ref==name or ref not in group:
                continue
            if ref=='c_fixed' and name!='c_slow':
                continue
            if ref.startswith('evo_') and name!='evo_loss':
                continue
            yield name,ref


def direction(comparison):
    """Describe both unrounded intervals relative to zero, separate from targets."""
    a,b = comparison['seed_ci_pct'],comparison['doc_ci_pct']
    if max(a[1],b[1]) < 0:
        return 'ниже'
    if min(a[0],b[0]) > 0:
        return 'выше'
    return 'неясно'


def compare(group,seeds=MAIN):
    rows = []
    complete = {k:list(v.values()) for k,v in group.items() if set(v) == set(seeds)}
    def interval(bounds):
        return '[{:+.3f}, {:+.3f}]'.format(*bounds)
    for name,ref in contrasts(complete):
        runs = complete[name]
        control = complete[ref]
        comparison = paired(runs,control)
        diff = comparison['delta_pct']
        wins = sum(p['delta_pct'] < 0 for p in comparison['pairs'])
        ratio = runs[0]['budget']['params']/control[0]['budget']['params']
        params = 100*(ratio-1)
        rows.append([name,ref, f'{diff:+.3f}',interval(comparison['seed_ci_pct']),
                     interval(comparison['doc_ci_pct']),f'{wins}/{len(seeds)}',direction(comparison),f'{params:+.2f}',
                     f"{comparison['speed_ratio']:.3f}", *thresholds(comparison,ratio,ref,runs[0]["wall"])])
    return rows


def seed_deltas(group,seeds=MAIN):
    """Individual per-seed contrasts, no pooling of incomplete campaigns."""
    result = []
    for name,ref in contrasts(group):
        values = group[name]
        matches = set(values)&set(group[ref])&set(seeds)
        if not matches:
            continue
        row = [name,ref]
        for s in seeds:
            if s not in matches:
                row.append('—')
                continue
            x,y = values[s],group[ref][s]
            require(x['data']==y['data'] and x['wall']==y['wall'] and x['seq']==y['seq']
                    and (x['wall'] or x['tokens']==y['tokens'])
                    and [d['n_tokens'] for d in x['docs']]==[d['n_tokens'] for d in y['docs']],
                    'different paired conditions')
            row.append(f"{100*math.expm1(x['nll']-y['nll']):+.3f}")
        result.append(row)
    return result


def control_matrix(group,seeds=MAIN):
    """Show the fixed architectural controls together, using only complete seeds."""
    refs = ('flat_both','narrow','tied','two_stage','wide')
    if len(seeds)==2:
        refs = tuple(k for k in refs if k!='tied')
    ready = {k:v for k,v in group.items() if set(v)==set(seeds)}
    if not set(refs)<=ready.keys():
        return refs,[]
    rows = []
    for name,runs in sorted(ready.items()):
        if name in refs:
            continue
        row = [name]
        for ref in refs:
            delta = fmean(runs[s]['nll']-ready[ref][s]['nll'] for s in seeds)
            row.append(f'{100*math.expm1(delta):+.2f}')
        rows.append(row)
    return refs,rows


def sensitivity(group):
    """Dev-only descriptive check. Do not change threshold decisions."""
    rows = []
    for name, ref in (*contrasts(group), ('two_stage', 'flat_both')):
        if any(set(group.get(k, {})) != set(MAIN) for k in (name, ref)):
            continue
        delta = [group[name][s]['nll'] - group[ref][s]['nll'] for s in MAIN]
        subset = [fmean(delta[:i] + delta[i+1:]) for i in range(len(MAIN))]
        full = fmean(delta)
        pivot = max(range(len(MAIN)), key=lambda i: abs(subset[i] - full))
        fmt = lambda x: f'{100*math.expm1(x):+.3f}'
        rows.append([name, ref, fmt(full), fmt(min(subset)), fmt(max(subset)),
                     str(MAIN[pivot]), 'да' if min(subset) < 0 < max(subset) else 'нет'])
    return rows
