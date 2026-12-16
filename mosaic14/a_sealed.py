"""Recompute A effects from sealed2 journals. No model loading or evaluation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from .a_combo import estimate, SEEDS
else:
    from a_combo import estimate, SEEDS

FREEZE = '3e0db09d983a22a418e04ad771773edbbc843b05e3501fd942f3f9ed2e39f164'
NAMES = ('a_layer_norm','hier_both','flat_both','two_stage','narrow','wide','tied')


def analyze(root):
    raw = (root/'freeze.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=FREEZE:
        raise ValueError('wrong XIV freeze')
    plan = json.loads(raw)
    runs = {entry['name']:entry for entry in plan['runs']}
    if len(runs)!=138:
        raise ValueError('expected 138 frozen entries')
    transfers = json.loads((root/'transfers.json').read_bytes())
    if transfers['freeze_sha256']!=FREEZE or set(transfers['files'])!=set(runs):
        raise ValueError('transfer mismatch')
    lengths = None
    values = {}
    for key,entry in runs.items():
        data = (root/key/'sealed.jsonl').read_bytes()
        if hashlib.sha256(data).hexdigest()!=transfers['files'][key]:
            raise ValueError(key+' failed transfer')
        row = json.loads(data)
        if row['event']!='sealed' or row['freeze_sha256']!=FREEZE or row['manifest_sha256']!=plan['manifest_sha256']:
            raise ValueError(key+' split mismatch')
        if any(row[k]!=v for k,v in entry.items()):
            raise ValueError(key+' checkpoint mismatch')
        if key.startswith('wall_'):
            if row['config']['wall_s']!=48 or row['train_s']<48 or row['tokens']!=8192*row['step']:
                raise ValueError(key+' invalid wall budget')
        elif row['tokens']!=33554432:
            raise ValueError(key+' invalid token budget')
        sizes = [d['n_tokens'] for d in row['docs']]
        if lengths is None:
            lengths = sizes
        if (sizes!=lengths or sum(sizes)!=670806 or row['n_tokens']!=670806
                or [d['id'] for d in row['docs']]!=list(range(128))):
            raise ValueError(key+' document mismatch')
        loss = np.array([d['nll_sum'] for d in row['docs']])
        if (not np.isfinite(loss).all() or not np.isclose(loss.sum(),row['nll_sum'],rtol=1e-10)
                or not np.isclose(np.exp(loss.sum()/sum(sizes)),row['ppl'],rtol=1e-10)):
            raise ValueError(key+' loss mismatch')
        values[key] = loss

    def block(prefix,names,seeds):
        totals = {name:np.stack([values[f'{prefix}{name}_{seed}'] for seed in seeds]) for name in names}
        result = dict(seeds=seeds,
                      per_seed={k:np.exp(a.sum(1)/sum(lengths)).tolist() for k,a in totals.items()},
                      pooled={k:float(np.exp(a.sum()/(sum(lengths)*len(seeds)))) for k,a in totals.items()},
                      hier_vs={k:estimate(totals['hier_both']-a,lengths) for k,a in totals.items()
                               if k not in ('hier_both','a_layer_norm')})
        if 'a_layer_norm' in names:
            result['layer_vs'] = {k:estimate(totals['a_layer_norm']-a,lengths) for k,a in totals.items()
                                  if k!='a_layer_norm'}
        return result

    return dict(freeze=FREEZE,checked=len(values),tokens=block('',NAMES,SEEDS),
                wall=block('wall_',NAMES[1:],SEEDS),large=block('large_',NAMES[1:-1],SEEDS[:2]))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw',type=Path)
    print(json.dumps(analyze(p.parse_args().raw),indent=2,allow_nan=False))
