"""Audit the frozen dev interventions against each original training journal."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

SEEDS = (101,113,127,139,151,163)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def paired(deltas):
    mean = statistics.mean(deltas)
    half = statistics.stdev(deltas)*2.570581835636305/math.sqrt(len(deltas))
    return dict(per_seed_pct=[100*math.expm1(x) for x in deltas],
                pooled_pct=100*math.expm1(mean),
                seed_ci95_pct=[100*math.expm1(mean-half),100*math.expm1(mean+half)])


def summarize(probe, root):
    results = json.loads(probe.read_text(encoding='utf8'))
    freeze = (root/'freeze.json').read_bytes()
    runs = {item['name']:item for item in json.loads(freeze)['runs']}
    check(len(results)==12,'expected exactly twelve interventions')
    models = {}
    sample = None
    for name,norm in [('hier_both','rms'),('a_layer_norm','layer')]:
        deltas = {'swap_norm':[], 'remove_skip':[]}
        ratios, energies = [], []
        for seed in SEEDS:
            key = f'{name}_{seed}'
            r = results[key]
            check(r['checkpoint_sha256']==runs[key]['checkpoint_sha256']
                  and r['config']==runs[key]['config'],key+' mismatch with freeze')
            log = (root/key/'metrics.jsonl').read_text(encoding='utf-8-sig')
            rows = list(map(json.loads,log.splitlines()))
            expected = [v for v in rows if v['event']=='dev'][-1]
            check(r['version']==1 and r['split']=='dev' and rows[-1]['event']=='end',key)
            check(r['data_sha256']==rows[0]['data_sha256'] and r['config']==rows[0]['config'],key)
            check(r['config']['seed']==seed and r['config']['model'].get('stage_norm','rms')==norm,key)
            before = r['rows']['original']['docs']
            check(before==expected['docs'] and len(before)==60,key+' restore mismatch')
            lengths = [(d['id'],d['n_tokens']) for d in before]
            count = sum(n for _,n in lengths)
            check(count==321863,key)
            for condition, series in deltas.items():
                docs = r['rows'][condition]['docs']
                check([(d['id'],d['n_tokens']) for d in docs]==lengths,key)
                series.append(math.fsum(x['nll_sum']-y['nll_sum'] for x,y in zip(docs,before))/count)
            depth = r['depth']
            if sample is None:
                sample = depth['doc_ids']
            check(depth['doc_ids']==sample and depth['n_tokens']==256*len(sample),key)
            layers = depth['layers']
            check(len(layers)==6 and len(sample)==32,key)
            ratio = layers[0]['grad_residual']/layers[-1]['grad_residual']
            check(math.isclose(ratio,depth['grad_ratio']),key)
            ratios.append(ratio)
            energies.append([layer['mean_energy_fraction'] for layer in layers])
        models[name] = dict(**{k:paired(v) for k,v in deltas.items()},
                            grad_ratio=ratios,median_ratio=statistics.median(ratios),
                            median_mean_energy=[statistics.median(v) for v in zip(*energies)])
    return dict(seeds=SEEDS,depth_docs=sample,models=models,
                freeze_sha256=hashlib.sha256(freeze).hexdigest(),
                probe_sha256=hashlib.sha256(probe.read_bytes()).hexdigest())


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('probe',type=Path)
    p.add_argument('raw',type=Path)
    args = p.parse_args()
    print(json.dumps(summarize(args.probe,args.raw),indent=2,allow_nan=False))
