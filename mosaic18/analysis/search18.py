"""Dev cost of disjoint experiments, counting reused controls only once."""
import csv
import json
from pathlib import Path
import sys
from .queue18 import fragment
from .selection18 import flop_per_token


def costs(runs):
    grid = list(fragment('lower')) + list(fragment('boundary'))
    groups = {
        'dense_lr_pilot': [j['id'] for j in grid if j['id'].startswith('n')],
        'matrix_lr_pilot': [j['id'] for j in grid if j['id'].startswith('m')],
        'dense_lr_long': ['n05','n075','longnp025','longnr05f025'],
        'matrix_lr_long': ['m05','m075','longmp025','longmr05f025'],
        'dense_extra': ['w512g05','w512_gate'],
        'bank_extra': ['mg05','long640','long640gate'] +
                      [j['id'] for j in fragment('width') if j['id'] != 'w512g05'] +
                      [j['id'] for j in fragment('640') if j['id'] != 'w640_untied'],
        'untied_control': ['w640_untied'],
    }
    seen = set()
    for group, ids in groups.items():
        results = []
        for name in ids:
            if name in seen:
                raise ValueError('Duplicated control')
            seen.add(name)
            r = json.loads((runs/name/'result.json').read_bytes())
            if r['seed'] != 180701 or r['step'] not in (2048,8192):
                raise ValueError(name)
            results.append(r)
        yield dict(group=group, count=len(ids), targets=sum(r['tokens'] for r in results),
                   train_seconds=sum(r['seconds'] for r in results),
                   wall_seconds=sum(r['wall_seconds'] for r in results),
                   train_flop=sum(flop_per_token(r['variant'])*r['tokens'] for r in results),
                   ids=' '.join(ids))
    actual = {p.parent.name for p in runs.glob('*/result.json')
              if json.loads(p.read_bytes()).get('seed') == 180701}
    if seen != actual:
        raise ValueError(seen ^ actual)


if __name__ == '__main__':
    rows = list(costs(Path(sys.argv[1])))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
