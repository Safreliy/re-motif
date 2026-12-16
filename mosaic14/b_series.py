"""Paired dev comparisons for B. Requires all six seeds and checks the full budget."""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .b_summary import validate_reference, summarize
else:
    from b_summary import validate_reference, summarize

SEEDS = (101,113,127,139,151,163)
NAMES = ('b_mixed','hier_both','flat_both','narrow','wide','two_stage','tied')


def estimate(delta, counts):
    """delta contains document NLL sums (six seeds x documents)."""
    if delta.shape != (len(SEEDS),len(counts)) or not np.isfinite(delta).all():
        raise ValueError('expected six finite paired contrasts')
    effects = delta.sum(axis=1)/counts.sum()
    mean = effects.mean()
    half = 2.570581835636305 * effects.std(ddof=1)/np.sqrt(len(SEEDS))
    draws = np.random.default_rng(14007).integers(len(counts),size=(10000,len(counts)))
    doc_samples = delta.mean(axis=0)[draws].sum(axis=1)/counts[draws].sum(axis=1)
    leave_one_out = (effects.sum()-effects)/(len(SEEDS)-1)
    return dict(per_seed_pct=(100*np.expm1(effects)).tolist(),
                omit_one_seed_pct=(100*np.expm1(leave_one_out)).tolist(),
                mean_pct=float(100*np.expm1(mean)),
                seed_ci95_pct=(100*np.expm1([mean-half,mean+half])).tolist(),
                document_ci95_pct=(100*np.expm1(np.quantile(doc_samples,[.025,.975]))).tolist())


def one(root, name, seed):
    path = root/f'{name}_{seed}'/'metrics.jsonl'
    events = list(map(json.loads,path.read_text(encoding='utf8').splitlines()))
    start, end = events[0], events[-1]
    cfg = start['config']
    if (start['event'] != 'start' or end['event'] != 'end' or end['step'] != 4096
            or cfg.get('wall_s') or cfg['seed'] != seed or cfg['lr'] != .0015
            or cfg['steps'] != 4096 or cfg['batch'] != 32 or cfg.get('dev_docs',0)):
        raise ValueError(f'incorrect run: {path}')
    dev, = [e for e in events if e['event']=='dev' and e['step']==4096]
    docs = dev['docs']
    if ([d['id'] for d in docs] != list(range(60)) or dev['tokens'] != 4096*8192
            or sum(d['n_tokens'] for d in docs) != dev['n_tokens'] or dev['n_tokens'] != 321863
            or abs(sum(d['nll_sum'] for d in docs)-dev['nll_sum']) > 1e-6):
        raise ValueError(f'inconsistent dev sample: {path}')
    return start,dev


def run(root, probes=False):
    totals, runs, details = {}, {}, dict(seeds=SEEDS)
    reference = None
    for name in NAMES:
        runs[name] = [one(root,name,seed) for seed in SEEDS]
        totals[name] = np.array([[d['nll_sum'] for d in dev['docs']] for _,dev in runs[name]])
        for start,dev in runs[name]:
            layout = (start['data_sha256'],[d['n_tokens'] for d in dev['docs']])
            if reference is None:
                reference = layout
            if layout != reference:
                raise ValueError('different data across models')
        details[name] = dict(train_s=[dev['train_s'] for _,dev in runs[name]],
                             ppl=np.exp(totals[name].sum(axis=1)/321863).tolist())
    for (mixed,_),(hier,_) in zip(runs['b_mixed'],runs['hier_both']):
        if (mixed['budget'] != hier['budget'] or mixed['graph']['routes'] != hier['graph']['routes']
                or mixed['graph'].get('hetero_mode') != 'mixed'
                or mixed['graph'].get('align_channels',False)):
            raise ValueError('incorrect B comparison')
    counts = np.array(reference[1])
    details['b_vs'] = {name:estimate(totals['b_mixed']-totals[name],counts)
                       for name in NAMES[1:]}
    if probes:
        effects = {}
        freeze = json.loads((root/'freeze.json').read_text(encoding='utf8'))
        details['probe_s'] = []
        for seed,(start,dev) in zip(SEEDS,runs['b_mixed']):
            raw = json.loads((root/f'b_probe_{seed}.json').read_text(encoding='utf8'))
            record, = [r for r in freeze['runs'] if r['name']==f'b_mixed_{seed}']
            if (any(raw[key] != record[key] for key in ('checkpoint_sha256','config','step'))
                    or raw['data_sha256'] != freeze['data_sha256']):
                raise ValueError('probe does not match frozen run')
            details['probe_s'].append(raw['elapsed_s'])
            validate_reference(raw,start,dev)
            summary = summarize(raw)
            if summary['n_docs'] != 60:
                raise ValueError('incomplete dev probe')
            for row in raw['rows'][1:-1]:
                key = row['op']+'_'+','.join(map(str,row['ids']))
                effects.setdefault(key,[]).append([d['nll_sum'] for d in row['docs']])
        if len(effects) != 14 or any(len(v) != len(SEEDS) for v in effects.values()):
            raise ValueError('inconsistent probe operations')
        details['interventions'] = {}
        for key,v in effects.items():
            delta = np.asarray(v)-totals['b_mixed']
            details['interventions'][key] = dict(estimate(delta,counts),
                                                 positive_seed_docs=int((delta>0).sum()))
        details['drop_contrasts'] = {
            f'{i}_vs_{i+4}':estimate(np.asarray(effects[f'drop_{i}'])-effects[f'drop_{i+4}'],counts)
            for i in range(4)}
    return details


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw',type=Path)
    parser.add_argument('--probes',action='store_true')
    args = parser.parse_args()
    print(json.dumps(run(args.raw,args.probes),indent=2,allow_nan=False))
