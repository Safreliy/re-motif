"""Rank all prespecified 8192-step dev runs by interpolated NLL at 420 s."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from .freeze18 import check_map, freeze
from .selection18 import compare
from .select_lr18 import choose


def rank(paths):
    rows = list(compare(paths))
    groups = [[], []]
    for row in rows:
        if row['axis'] != 'seconds':
            continue
        if row['steps'] != 8192 or row['seed'] != 180701 or row['cap'] != 420:
            raise ValueError('Expected 420 s on matched 8192-step trajectories')
        if abs(row['params'] / 73425920 - 1) > .01 or row['graph']:
            raise ValueError('Unexpected size or optimization')
        groups[int(row['variant'] != 'narrow')].append(row)
    if sum(map(len, groups)) != len(paths) or not all(groups):
        raise ValueError('Missing time comparison')
    winners = [min(g, key=lambda r: (r['nll'], r['params'], r['run'])) for g in groups]
    return rows, winners


def select(runs, names):
    rows, winners = rank([runs/name for name in names])
    recipes = []
    for row in winners:
        path = runs/row['run']
        args = json.loads((path/'args.json').read_bytes())
        if args['variant'] != row['variant'] or args.get('deterministic'):
            raise ValueError('Unexpected variant or path')
        if args['variant'] != 'narrow':
            check_map(args['variant'], json.loads((path/'ffn.json').read_bytes()))
        recipes.append({k: args[k] for k in ('variant','lr','ffn_lr','local_lr')
                        if args.get(k) is not None})
    return rows, winners, recipes


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('runs', type=Path)
    parser.add_argument('csv', type=Path)
    parser.add_argument('recipes', type=Path)
    parser.add_argument('--freeze', nargs=2, type=Path, metavar=('PACKAGE','MANIFEST'))
    options = parser.parse_args()
    names = ['n05','n075','m05','m075','mg05','long640','long640gate']
    names += [j['id'] for j in choose(options.runs)]
    rows, winners, recipes = select(options.runs, names)
    with options.csv.open('x', newline='', encoding='utf8') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    with options.recipes.open('x', encoding='utf8') as out:
        json.dump(recipes, out, indent=2)
    print(json.dumps(winners, indent=2))
    if options.freeze:
        if len(names) != 11 or len(set(names)) != 11 or len(rows) != 33:
            raise ValueError('Require all eleven distinct long runs on all three budgets')
        package, output = options.freeze
        manifest = freeze(recipes, json.loads(package.read_bytes()))
        manifest['selection_sha256'] = hashlib.sha256(options.csv.read_bytes()).hexdigest()
        manifest['dense_source'], manifest['bank_source'] = (r['run'] for r in winners)
        manifest['bank_map'] = json.loads((options.runs / manifest['bank_source'] / 'ffn.json').read_bytes())
        check_map(manifest['candidate'], manifest['bank_map'])
        with output.open('x', encoding='utf8') as out:
            json.dump(manifest, out, indent=2, allow_nan=False)
        print('Manifest SHA256', hashlib.sha256(output.read_bytes()).hexdigest())
