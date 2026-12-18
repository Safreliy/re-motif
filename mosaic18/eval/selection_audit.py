"""Offline, independent link between dev records, selection table and both frozen recipes."""
import argparse
import csv
import json
import math
from pathlib import Path

from .final import PINS, digest, read, require
from .validate import unpack

FIELDS = ('variant', 'lr', 'ffn_lr', 'local_lr')


def dev_score(folder):
    args, result = (read(folder/name) for name in ('args.json', 'result.json'))
    require(args['steps'] == result['step'] == 8192 and args['seed'] == result['seed'] == 180701
            and not args['seconds'] and not args.get('probe_a'), folder.name)
    require(result['variant'] == args['variant'] and result['tokens'] == 67108864, folder.name)
    require(all(result['files'][key] == PINS['files'][key]
                for key in ('train.bin','dev.bin','dev.idx','tokenizer.json')), 'split')
    points = {int(f.stem[4:]):f for f in folder.glob('dev_*.json')}
    trace = [json.loads(line) for line in (folder/'metrics.jsonl').read_bytes().splitlines()]
    times = [(m['seconds'],m['step']) for m in trace if m['step'] in points]
    low = max(t for t in times if t[0] < 420)
    high = min(t for t in times if t[0] > 420)
    require(high[1] - low[1] == args['eval_every'], 'missing intermediate score')
    def per_target(step):
        stats = read(points[step])
        unpack(stats, 'dev')
        return math.fsum(doc['nll_sum'] for doc in stats['docs']) / stats['tokens']
    frac = (420-low[0]) / (high[0]-low[0])
    nll = (1-frac)*per_target(low[1]) + frac*per_target(high[1])
    return dict(run=folder.name, params=result['params'], low=low[0], high=high[0],
                nll=nll, ppl=math.exp(nll), args_sha256=digest(folder/'args.json'),
                recipe={k:args.get(k) for k in FIELDS})


def audit(runs, table, freeze):
    plan = read(freeze)
    require(plan["selection_sha256"] == digest(table), "selection hash")
    with table.open(encoding='utf-8-sig') as f:
        rows = [r for r in csv.DictReader(f) if r['axis'] == 'seconds']
    ids = {r['run'] for r in rows}
    eligible = set()
    for f in runs.glob('*/args.json'):
        args = read(f)
        if (args.get('steps') == 8192 and args.get('seed') == 180701
                and not args.get('seconds') and not args.get('probe_a')
                and (f.parent/'result.json').exists()):
            eligible.add(f.parent.name)
    require(ids == eligible and len(ids) == len(rows), f'coverage {ids ^ eligible}')
    candidates = [[], []]
    for row in rows:
        score = dev_score(runs/row['run'])
        require(row['variant'] == score['recipe']['variant'] and float(row['cap']) == 420
                and int(row['params']) == score['params'] and row['interpolated'] == 'True'
                and all(math.isclose(float(row[k]), score[k], rel_tol=1e-12)
                        for k in ('low', 'high', 'nll', 'ppl')), row['run'])
        candidates[int(row['variant'] != 'narrow')].append(score)
    winners = [min(group, key=lambda s:(s['nll'],s['params'],s['run'])) for group in candidates]
    require(len(plan['recipes']) == 2, 'recipe count')
    for winner, recipe in zip(winners, plan['recipes']):
        require(winner['recipe'] == {k:recipe.get(k) for k in FIELDS}, winner['run']+' recipe')
    require(plan["dense_source"] == winners[0]["run"], "dense source")
    require(plan['bank_source'] == winners[1]['run'], 'bank source')
    require(plan['bank_map'] == read(runs/winners[1]['run']/'ffn.json'), 'bank map')
    return dict(freeze_sha256=digest(freeze), selection_sha256=digest(table),
                method='dev NLL interpolation at 420 s, 8192-step schedule',
                checked_ids=sorted(ids), narrow_source=winners[0]['run'], bank_source=winners[1]['run'],
                winners=winners)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ('runs','table','freeze'):
        parser.add_argument(key, type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
