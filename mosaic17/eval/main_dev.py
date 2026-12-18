"""Verify the six primary metadata records and summarize dev without weights."""
import argparse
import csv
import json
from pathlib import Path

from .final import manifest, require
from .paired import reduce


def summarize(runs):
    plan = json.loads(Path(__file__).with_name('pairs.json').read_bytes())
    pairs = plan[0]['pairs']
    ids = [run for pair in pairs.values() for run in pair]
    frozen = manifest(runs, plan, streamed=ids)
    scores = {}
    require(set(pairs) == {'170701', '170702', '170703'}, 'seeds')
    for pair in pairs.values():
        for variant, run in zip(('narrow', 'bank:matrix_gate'), pair):
            model = frozen['models'][run]
            a = model['args']
            require(a['variant'] == variant and a['steps'] == model['step'] == 8192 and
                    a['lr'] == .00075 and not a.get('seconds') and not a.get('stop_at') and
                    [a[k] for k in ('layers','d','heads','hidden')] == [12,1024,16,3072],
                    run+' protocol')
            scores[run] = json.loads((runs/run/'result.json').read_bytes())['dev']
    require(len({m['sha256'] for m in frozen['models'].values()}) == 6, 'duplicate weights')
    return list(reduce(dict(scores=scores, contrasts=plan, split='dev')))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('runs', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    rows = summarize(args.runs)
    with args.output.open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
