"""Promote a dev recipe to a long run or a synchronized timed dev comparison."""
import argparse
import json
from pathlib import Path
import re

from .freeze18 import recipe_args


def promote(name, args, *, timed=False, graph=False):
    if args['seed'] != 180701 or not re.fullmatch('[a-zA-Z0-9_]+', name):
        raise ValueError('Expected pilot seed 180701 and safe run name')
    if 'untied' in args['variant']:
        raise ValueError('Untied control outside main competition')
    recipe = {key: args[key] for key in ('variant', 'lr', 'ffn_lr', 'local_lr')
              if args.get(key) is not None}
    argv = ['-m', 'mosaic18.train', '--seed', '180701', '--steps', '8192',
            '--out', 'runs/'+name] + recipe_args(recipe)
    if timed:
        argv.extend(['--seconds', '420', '--eval-every', '0'])
    if graph:
        argv.append('--graph')
    return dict(id=name, args=argv, gib=.02)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('runs', type=Path)
    parser.add_argument('sources', nargs='+', help='new_name=pilot_id')
    parser.add_argument('--timed', action='store_true')
    parser.add_argument('--graph', action='store_true')
    options = parser.parse_args()
    jobs = []
    for spec in options.sources:
        name, source = spec.split('=')
        pilot = json.loads((options.runs/source/'args.json').read_bytes())
        if (options.runs/name).exists() or any(j['id'] == name for j in jobs):
            raise ValueError('Duplicate run name')
        jobs.append(promote(name, pilot, timed=options.timed, graph=options.graph))
    print(json.dumps(jobs, indent=2))
