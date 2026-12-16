"""Exploratory A+D factorial contrast on aligned final dev records only."""
import argparse
import json
import math
from pathlib import Path
import statistics

import numpy as np

SEEDS = (101,113,127,139,151,163)
MODELS = ('hier_both','a_layer_norm','evo_gradient','extra_combo')
T95 = {2:12.7062047364,3:4.3026527297,4:3.1824463053,5:2.7764451052,6:2.5705818356}


def read(path, name, seed, lr):
    content = path.read_text(encoding='utf-8-sig')
    if not content.endswith('\n'):
        # A snapshot can end inside the last record. Never score partial runs.
        return None
    rows = list(map(json.loads,content.splitlines()))
    if not rows or rows[-1]['event']!='end':
        return None
    first, end = rows[0], rows[-1]
    cfg = first['config']
    evo = name in ('extra_combo','evo_gradient')
    layer = name in ('extra_combo','a_layer_norm')
    model = cfg['model']
    expected = ('evolution' if evo else 'hier', 'layer' if layer else 'rms',True,'dense')
    if (model['kind'],model.get('stage_norm','rms'),model['stage_skip'],model['stage_scale'])!=expected:
        raise ValueError(f'wrong architecture in {path}')
    if cfg.get('evolution')!=({'rule':'gradient'} if evo else None):
        raise ValueError(f'wrong split rule in {path}')
    if (cfg['seed'],cfg['lr'],cfg['batch'],cfg['steps'],cfg.get('wall_s',0))!=(seed,lr,32,4096,0):
        raise ValueError(f'wrong recipe in {path}')
    dev = [r for r in rows if r['event']=='dev'][-1]
    if dev['step']!=4096 or dev['tokens']!=33554432 or end['tokens']!=dev['tokens']:
        raise ValueError(f'wrong budget in {path}')
    docs = dev['docs']
    lengths = [(d['id'],d['n_tokens']) for d in docs]
    totals = np.array([d['nll_sum'] for d in docs])
    if (len(docs)!=60 or sum(n for _,n in lengths)!=321863 or
            not math.isclose(math.exp(totals.sum()/321863),dev['ppl'],rel_tol=1e-10)):
        raise ValueError(f'wrong dev in {path}')
    return (first['data_sha256'],first['torch_version'],lengths),totals,end['train_s']


def estimate(delta, lengths):
    per_seed = delta.sum(axis=1)/sum(lengths)
    n = len(per_seed)
    avg = float(per_seed.mean())
    seed_ci = None
    if n>1:
        half = T95[n]*statistics.stdev(per_seed.tolist())/math.sqrt(n)
        seed_ci = [100*math.expm1(avg-half),100*math.expm1(avg+half)]
    idx = np.random.default_rng(14007).integers(len(lengths),size=(10000,len(lengths)))
    draws = delta.mean(axis=0)[idx].sum(1)/np.asarray(lengths)[idx].sum(1)
    return dict(delta_nats=avg,percent=100*math.expm1(avg),
                per_seed_pct=(100*np.expm1(per_seed)).tolist(),seed_ci95_pct=seed_ci,
                doc_ci95_pct=(100*np.expm1(np.quantile(draws,[.025,.975]))).tolist())


def analyze(root):
    grid = {}
    ref = None
    for lr in (0.0015,0.003):
        path = root/f'extra_combo_197_{lr}'/'metrics.jsonl'
        r = read(path,'extra_combo',197,lr)
        if r is None or (ref is not None and r[0]!=ref):
            raise ValueError('unmatched grid')
        ref = r[0]
        grid[lr] = float(r[1].sum()/321863)
    chosen = min(grid,key=lambda k:(grid[k],k))
    tuning = {}
    for lr in grid:
        values = {}
        for name in MODELS:
            path = root/f'{name}_197_{lr}'/'metrics.jsonl'
            run = read(path,name,197,lr)
            if run is None or run[0]!=ref:
                raise ValueError(f'unmatched tuning run {name}')
            values[name] = float(run[1].sum()/321863)
        h,a,d,c = (values[k] for k in MODELS)
        tuning[lr] = dict(ppl={k:math.exp(v) for k,v in values.items()},interaction_nats=c-a-d+h)
    times = {k:[] for k in MODELS}
    docs = {k:[] for k in MODELS}
    seeds,missing = [],[]
    for seed in SEEDS:
        path = root/f'extra_combo_{seed}'/'metrics.jsonl'
        if not path.is_file():
            missing.append(seed)
            continue
        combo = read(path,'extra_combo',seed,chosen)
        if combo is None:
            missing.append(seed)
            continue
        seeds.append(seed)
        for name in MODELS:
            r = combo if name=='extra_combo' else read(root/f'{name}_{seed}'/'metrics.jsonl',name,seed,.0015)
            if r is None or r[0]!=ref:
                raise ValueError(f'unpaired {name} {seed}')
            docs[name].append(r[1])
            times[name].append(r[2])
    if not seeds:
        raise ValueError('no complete extra_combo runs')
    lengths = [n for _,n in ref[2]]
    arrays = {k:np.stack(v) for k,v in docs.items()}
    h,a,d,c = (arrays[k] for k in MODELS)
    return dict(seeds=seeds,missing=missing,tune_nll=grid,tuning=tuning,chosen_lr=chosen,
                common_lr=chosen==.0015,train_s=times,
                ppl={k:np.exp(v.sum(axis=1)/sum(lengths)).tolist() for k,v in arrays.items()},
                combo_vs={k:estimate(c-arrays[k],lengths) for k in MODELS[:-1]},
                interaction=estimate(c-a-d+h,lengths))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw',type=Path)
    print(json.dumps(analyze(p.parse_args().raw),indent=2,allow_nan=False))
