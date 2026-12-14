"""Recompute validation means. Equal task counts and equal query N are required."""
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys

from bits import count

METHODS = ('ff','fl','hf','hl')


def records(root):
    with gzip.open(Path(root)/'logs.jsonl.gz') as f:
        for line in f:
            yield json.loads(line)


def compare(root1,root2):
    old = {r['id']:r for r in records(root1) if not r['config'].get('pretrain')}
    new = {r['id']:r for r in records(root2)}
    assert old.keys()==new.keys()
    changed = [k for k,r in old.items() if r['support']['ids_hash']!=new[k]['support']['ids_hash']]
    replayed = [k for k,r in old.items() if r['pred_hash']==new[k]['pred_hash'] and k not in changed]
    assert all(old[k]['task']==15 and old[k]['rep']==2 for k in changed)
    return dict(changed=len(changed),unchanged=len(old)-len(changed),identical_predictions=len(replayed))


def rank(*roots):
    trials = defaultdict(lambda: defaultdict(dict))
    for root in roots:
        for r in records(root):
            c = r['config']
            if c.get('pretrain'):
                continue
            assert r['phase']=='val' and r['shot']==20 and r['n']==500
            by_method = trials[c['id'].split('_')[0]][r['method']]
            coord = r['task'],r['seed'],r['rep']
            assert coord not in by_method
            by_method[coord] = r
    table = []
    for candidate, cells in sorted(trials.items()):
        metrics = {}
        bits = 0
        for m in METHODS:
            group = cells[m]
            assert set(group)=={(t,s,r) for t in range(12,16) for s in range(100,103) for r in range(3)}
            c = next(iter(group.values()))['config']
            metrics[m] = sum(r['correct'] for r in group.values())
            bits += count(dict(c,hier=m[0]=='h',route='learned' if m[1]=='l' else 'fixed'),16)['total']
        score = sum(metrics.values())
        table.append(dict(id=candidate,correct=score,total=72000,pct=score/720,
                          methods={m:v/180 for m,v in metrics.items()},bits16_sum=bits,
                          config={k:c[k] for k in ('W','L','K','M','steps','tau','route_bias',
                                                  'gain','diversity','lr','route_lr','addr_lr') if k in c}))
    return sorted(table,key=lambda r:(-r['correct'],r['bits16_sum'],r['id']))


if __name__=='__main__':
    print(json.dumps(rank(*sys.argv[1:]),indent=1))
