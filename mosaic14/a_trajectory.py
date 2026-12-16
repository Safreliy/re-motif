"""Paired dev dynamics for the residual finalist. Read only complete token runs."""
import argparse
import json
import math
from pathlib import Path
import statistics

import numpy as np
import torch
if __package__:
    from .a_compare import inspect, check
else:
    from a_compare import inspect, check

SEEDS = (101,113,127,139,151,163)
STEPS = (1024,2048,3072,4096)
NAMES = ('a_layer_norm','hier_both','flat_both','two_stage','narrow','wide','tied')


def read_run(folder, name, seed):
    conditions, lengths, info = inspect(folder)
    check(info['name']==name and conditions['seed']==seed,'preset mismatch')
    check((conditions['steps'],conditions['lr'],conditions['batch'],conditions['seq']) ==
          (4096,0.0015,32,256),'unexpected main run')
    check(len(lengths)==60 and sum(n for _,n in lengths)==321863,'unexpected dev')
    log = (folder/'metrics.jsonl').read_text(encoding='utf-8-sig')
    rows = [row for row in map(json.loads, log.splitlines()) if row['event']=='dev']
    check(tuple(row['step'] for row in rows)==STEPS,'unmatched evaluation cadence')
    values = []
    for row in rows:
        check([(d['id'],d['n_tokens']) for d in row['docs']]==lengths,'document mismatch')
        nll = math.fsum(d['nll_sum'] for d in row['docs'])/321863
        check(math.isclose(math.exp(nll),row['ppl'],rel_tol=1e-10),'dev PPL mismatch')
        values.append(nll)
    return conditions, lengths, values, info['train_s'], [d['nll_sum'] for d in rows[-1]['docs']]


def contrasts(left,right):
    """Per-step paired log ratios. Intervals across seeds use t(5)."""
    output = []
    for step, xx, yy in zip(STEPS,np.array(left).T,np.array(right).T):
        delta = (xx-yy).tolist()
        avg = statistics.mean(delta)
        half = 2.570581835636305*statistics.stdev(delta)/math.sqrt(6)
        output.append(dict(step=step,delta_nats=delta,
                           pooled_pct=100*math.expm1(avg),
                           seed_ci95_pct=[100*math.expm1(avg-half),100*math.expm1(avg+half)],
                           wins=sum(v<0 for v in delta)))
    return output


def analyze(root):
    all_runs, docs = {}, {}
    ref = None
    for name in NAMES:
        nll = []
        time = []
        docs[name] = []
        for seed in SEEDS:
            conditions, lengths, values, elapsed, totals = read_run(root/f'{name}_{seed}',name,seed)
            conditions.pop('seed')
            if ref is None:
                ref = conditions, lengths
            check((conditions,lengths)==ref,'unpaired runs')
            nll.append(values)
            time.append(elapsed)
            docs[name].append(totals)
        all_runs[name] = dict(nll=nll,train_s=time)
    samples = np.random.default_rng(14007).integers(len(lengths),size=(10000,len(lengths)))
    denominator = np.array([n for _,n in lengths])[samples].sum(1)

    def compare(left,right):
        result = contrasts(all_runs[left]['nll'],all_runs[right]['nll'])
        d = (np.array(docs[left])-np.array(docs[right])).mean(0)
        boot = d[samples].sum(1)/denominator
        terminal = result[-1]
        terminal['doc_ci95_pct'] = (100*np.expm1(np.quantile(boot,[.025,.975]))).tolist()
        delta = np.array(terminal['delta_nats'])
        terminal['omit_one_seed_pct'] = (100*np.expm1((delta.sum()-delta)/(len(delta)-1))).tolist()
        return result

    return dict(conditions=conditions,seeds=SEEDS,steps=STEPS,runs=all_runs,
                layer_vs_control={k:compare('a_layer_norm',k) for k in NAMES[1:]},
                hier_vs_control={k:compare('hier_both',k) for k in NAMES[2:]})


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw',type=Path)
    torch.set_num_threads(1)
    print(json.dumps(analyze(p.parse_args().raw),indent=2,allow_nan=False))
