"""Rank all declared K20 development recipes and separately verify growth."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

from .panel import read_rows, validation
from .raw import check


def ranking(entries):
    """Rank by iterative application of the preregistered tie rule."""
    result = []
    pool = list(entries)
    while pool:
        top = max(x['average'] for x in pool)
        eligible = [x for x in pool if top-x['average'] <= .5+1e-10]
        # Equal mean numbers of correctly classified examples are exact ties.
        winner = min(eligible, key=lambda x: (round(x['forgetting'], 10), x['seconds'], x['index']))
        result.append(winner['label'])
        pool.remove(winner)
    return result


def tables(root, plan):
    @lru_cache(None)
    def data(source):
        return list(read_rows([root/(source+'scores.jsonl.gz')]))

    @lru_cache(None)
    def trace(name):
        records = json.loads((root/(name+'.json')).read_bytes())
        index = {r['name']: r for r in records}
        check(len(index) == len(records), 'duplicate trace')
        return index

    entries = []
    for index, spec in enumerate(plan['pairs']):
        label, left, right = spec
        block = []
        inherited = {}
        for branch, (name, recipe, inner, probe) in zip(('L', 'N'), (left, right)):
            check((inner == 'identity') == (branch == 'L'), 'incorrect branch')
            rows = [r for r in data(name) if r['recipe'] == recipe and r['inner'] == inner]
            check(rows and all(r['phase'] == 'hold' and r['k'] == 20 for r in rows), 'not K20 hold')
            check({r['seed'] for r in rows} == set(plan['seeds']), 'different seeds')
            seen = {}
            for r in rows:
                if r['mode'] == 'cum' and r['pos'] == 2:
                    p = trace(probe)[r['name']]
                    check(p['parent'] == r['parent'] and p['original'] == r['accuracy'][0],
                          'unverified probe')
                    first = next(x for x in rows if x['name'] == r['parent'])
                    check(first['pos'] == 1, 'birth at wrong step')
                    if p['inherited_sites']:
                        check(first['choice'] >= 0 and first['method'] == 'growth', 'not a birth')
                        seen[p['name']] = p['inherited_sites']
            inherited[branch] = seen
            # Re-index only for the statistical join. Original job names remain intact.
            block.extend({**r, 'recipe': 0} for r in rows)
        stats = validation(block)[0]
        entries.append(dict(label=label, index=index, growth=all(inherited.values()),
                            inherited_calls=inherited, **stats))
    check(len(set(e['label'] for e in entries)) == len(entries), 'duplicate labels')
    return dict(entries=entries, original=ranking(entries),
                growth=ranking([x for x in entries if x['growth']]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('spec', type=Path)
    args = parser.parse_args()
    plan = json.loads(args.spec.read_bytes())
    print(json.dumps(tables(args.root, plan), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
