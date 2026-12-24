"""Pin the original 18 runs before admitting any seed 28/29 log."""
import json
from pathlib import Path

from .ledger import CONTROLS, SEEDS, read, require, selection

ROOT = Path(__file__).resolve().parent


def snapshot(runs):
    central = [r for r in runs if r['series'] == 'central'
               and r['id'] in ('abc', *CONTROLS)]
    index = {(r['id'], r['seed']): r for r in central}
    keys = [(name, seed) for name in ('abc', *CONTROLS) for seed in SEEDS]
    require(len(central) == len(index) and set(index) == set(keys),
            'need exactly three ABC starts and fifteen controls')
    result = selection(central)
    result['inputs'] = [{k: index[key][k] for k in ('id', 'seed', 'weights', 'log_sha')}
                        for key in keys]
    return result


def lock(root=ROOT, create=False):
    state = snapshot([read(p) for p in sorted((root/'main').glob('*/*.jsonl'))])
    path = root/'selected-25-27.json'
    if create and not path.exists():
        require(not any((root/'extension').glob('*/*.jsonl')), 'extension already started')
        with path.open('x') as out:
            json.dump(state, out, indent=2, allow_nan=False)
            out.write('\n')
    require(path.exists() and json.loads(path.read_text()) == state,
            'original selection missing or changed')
    return state


def registry(root=ROOT):
    winner = lock(root)['winner']
    expected = {(kind, seed) for kind in ('abc', winner) for seed in (28, 29)}
    rows = []
    for path in sorted((root/'extension').glob('*/*.jsonl')):
        run = read(path, series='extension')
        key = run['id'], run['seed']
        require(key in expected, 'unexpected or duplicate extension run')
        expected.remove(key)
        rows.append(dict(job_id=path.parent.name, candidate=run['id'], seed=run['seed'],
                         log=path.relative_to(root.parent.parent).as_posix()))
    require(not expected and len({r['job_id'] for r in rows}) == 4, 'incomplete extension')
    return dict(extension=dict(runs=rows),
                artifacts=dict(primary_selection='mosaic26/b/selected-25-27.json'))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--registry', action='store_true')
    if parser.parse_args().registry:
        print(json.dumps(registry(), indent=2))
    else:
        print(lock(create=True)['winner'])
