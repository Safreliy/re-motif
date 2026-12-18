"""Accounting for direct wall-clock pairs. Reads mirrored metadata only."""
import csv
import json
import math
from pathlib import Path
import sys

from mosaic18.eval.validate import unpack
from .selection18 import flop_per_token
from .freeze18 import SEEDS


def pair(runs, plan, seed):
    ids = plan['pairs'][str(seed)]
    rows = []
    identity = set()
    for i, name in enumerate(ids):
        root = runs/name
        a = json.loads((root/'args.json').read_bytes())
        result = json.loads((root/'result.json').read_bytes())
        metrics = list(map(json.loads,(root/'metrics.jsonl').read_text().splitlines()))
        recipe = plan['recipes'][i]
        if any(a.get(k) != recipe.get(k) for k in ('variant','lr','ffn_lr','local_lr')):
            raise ValueError('Changed recipe')
        if (a['seed'], a['seconds'], a['steps'], a['save'], a['eval_every'], a['stop_at'],
                a['graph'], a['batch'], a['context']) != (seed,420,8192,True,0,0,False,16,512):
            raise ValueError('Changed timed run')
        identity.add((result['stream_sha256'], result['init_rest_sha256']))
        t, step = result['seconds'], result['step']
        if not (result['budget_met'] and 420 <= t < math.inf and metrics[-1]['seconds'] == t
                and metrics[-1]['step'] == step and result['tokens'] == step*8192
                and all(r['seconds'] < 420 for r in metrics[:-1])):
            raise ValueError('Timed budget mismatch')
        if i and json.loads((root/'ffn.json').read_bytes()) != plan['bank_map']:
            raise ValueError('Bank map changed')
        n, loss = unpack(result['dev'], 'dev')
        rows.append(dict(run=name, steps=step, seconds=t, excess_ms=1000*(t-420),
                         prepare_s=result['prepare_s'], wall_s=result['wall_seconds'],
                         tokens=step*8192, train_flop=step*8192*flop_per_token(a['variant']),
                         dev_ppl=math.exp(loss.sum()/n.sum())))
    if len(identity) != 1 or len(rows) != 2:
        raise ValueError('Unpaired data or initialization')
    return dict(seed=seed, **{prefix+'_'+k:v for prefix,row in zip(('dense','bank'),rows)
                            for k,v in row.items()},
                **{k+'_pct':100*(rows[1][k]/rows[0][k]-1)
                   for k in ('tokens','train_flop','dev_ppl')})


if __name__ == '__main__':
    runs = Path(sys.argv[1])
    plan = json.loads((runs/'freeze.json').read_bytes())
    rows = [pair(runs, plan, seed) for seed in SEEDS]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
