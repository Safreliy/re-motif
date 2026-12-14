"""Run from repository root. No RGB arrays or test labels needed."""
import json
from hashlib import sha256
from experiments.mosaic6.protocol import SHA, orders, load_tasks, ids


def digest(x):
    return sha256(json.dumps(x, separators=(',', ':')).encode()).hexdigest()


def main():
    path = 'docs/mosaic5/splits.json'
    tasks = load_tasks(path)
    seen = {'c100': set(), 'c10': set()}
    fine = {'c100': [], 'c10': []}
    info = {}
    for task, t in sorted(tasks.items()):
        name = t['dataset']
        fine[name].extend(t['classes'])
        for role in ('fit', 'hold', 'confirm'):
            for row in t.get(role, []):
                assert len(row) == len(set(row)) and not seen[name].intersection(row)
                seen[name].update(row)
        record = dict(classes=t['classes'], split=t['split'], dataset=name,
                      query={r: digest(t[r]) for r in ('hold', 'confirm') if r in t and any(t[r])})
        if t['split'] != 'source':
            record['support100'] = []
            for s in range(32):
                support = ids(tasks, task, 100, s)
                record['support100'].append(digest(support))
                for row, pool in zip(support, t['fit'], strict=True):
                    assert len(row) == len(set(row)) == 100 and set(row) <= set(pool)
                assert ids(tasks, task, 20, s) == [r[:20] for r in support]
        info[task] = record
    for n, size in [('c100', 49975), ('c10', 49999)]:
        assert len(seen[n]) == size and sorted(fine[n]) == list(range(int(n[1:])))
    print(json.dumps(dict(path=path, sha256=SHA, tasks=info, dev=orders(True),
                          target=orders(), seeds=list(range(32)), audit=json.load(open(path))['audit']),
                     indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
