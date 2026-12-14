"""Count distinct RGB bytes among the frozen official target queries."""
import argparse
import hashlib
import json
from pathlib import Path
from data import read


def count(queries, c100, c10):
    out, hashes = {}, {}
    for name, path in [('c100', c100), ('c10', c10)]:
        pixels = read(path, name)[0]['test']
        sets = {}
        for task, groups in queries.items():
            if (name == 'c10') != (task == 'c10all'):
                continue
            for group in groups:
                for row in group:
                    key = hashlib.sha256(pixels[row].tobytes()).hexdigest()
                    sets.setdefault(key, []).append(row)
        hashes[name] = sets
        ids = [i for rows in sets.values() for i in rows]
        assert len(ids) == len(set(ids)) == dict(c100=4000, c10=10000)[name]
        out[name] = dict(rows=len(ids), distinct_rgb=len(sets),
                         repeats=[v for v in sets.values() if len(v) > 1])
    out['common'] = [{name: m[h] for name,m in hashes.items()}
                     for h in sorted(hashes['c100'].keys() & hashes['c10'].keys())]
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('test', type=Path)
    parser.add_argument('c100', type=Path)
    parser.add_argument('c10', type=Path)
    args = parser.parse_args()
    print(json.dumps(count(json.loads(args.test.read_text()), args.c100, args.c10), indent=2))
