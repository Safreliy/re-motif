"""Independent metrics audit. Usage: python -m experiments.mosaic2.audit --help."""
import argparse
import hashlib
import json
import math
from collections import defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path
from statistics import fmean

from . import tasks
from .stats import paired

KEY = ('phase','geometry','address','k','W','L','method','scale','family')
COST = ('map_bits','bank_bits','params','mac')
split_hash = lru_cache(None)(tasks.split_hash)


def seed(bank, program, w, depth):
    name = f'm2/{bank}/{program}/{w}/{depth}'
    return int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)


def baseline(base):
    results = defaultdict(dict)
    for path in sorted(base.glob('seed*/metrics.jsonl')):
        for r in map(json.loads, path.read_text().splitlines()):
            if (r['split'],r['n'],r['width'],r['depth']) != ('test',32,16,4):
                continue
            assert (r['geometry'],r['k']) == ('B',16)
            key = r['seed'], r['program']
            values = results[r['method']]
            assert key not in values
            values[key] = r['nmse']
    assert set(results) == {'transfer','half'}
    assert all(set(v) == set(product(range(2,7), range(16))) for v in results.values())
    return {m: fmean(v.values()) for m,v in sorted(results.items())}


def check(r):
    phase, family, w, depth = (r[k] for k in ('phase','family','W','L'))
    assert phase in ('val','test')
    assert (w,depth) in ((16,4),(32,4),(16,8))
    assert (r['shots'],r['queries'],r['updates']) == (32,512,200)
    assert r['split_hash'] == split_hash(phase, w, family)
    assert r['map_seed'] == seed(r['bank_seed'], r['program_id'], w, depth)
    layout = 1000+r['bank_seed'] if r['geometry'] in ('bridge','perm') else 0
    assert layout == r['layout_seed']
    assert sum(r['map_breakdown'].values()) == r['map_bits']
    for field in (*COST,'nmse','soft_nmse','train_nmse','seconds','peak_bytes'):
        assert math.isfinite(r[field]) and r[field] >= 0, field
    if r['geometry']=='B' and r['address'] in ('tile','row','edge') and r['method'] in ('random','transfer'):
        slots = (w-1)*depth*dict(tile=1,row=2,edge=4)[r['address']]
        assert r['map_bits'] == slots*(r['k']-1).bit_length()
        assert r['bank_bits'] == 128*r['k']


def summarize(files):
    groups = defaultdict(dict)
    for path in files:
        for line, raw in enumerate(path.read_text().splitlines(), 1):
            r = json.loads(raw)
            try:
                check(r)
                group = groups[tuple(r[k] for k in KEY)]
                cell = r['bank_seed'], r['program_id']
                assert cell not in group, 'duplicate'
                group[cell] = r
            except Exception as err:
                raise ValueError(f'{path}:{line}') from err
    assert groups
    output = []
    pairs = defaultdict(dict)
    for key, group in sorted(groups.items()):
        g = dict(zip(KEY,key))
        output.append(g)
        p = tasks.program_ids(g['phase'], g['family'])
        b = list(range(10,15)) if g['phase']=='test' else [0,1]
        assert set(group) == set(product(b,p)), (key, len(group))
        for field in COST:
            values = {r[field] for r in group.values()}
            assert len(values) == 1, (key, field, values)
            g[field] = values.pop()
        a = [[group[i,j]['nmse'] for j in p] for i in b]
        g.update(by_seed=dict(zip(b,map(fmean,a))),
                 by_program=dict(zip(p,map(fmean,zip(*a)))),
                 mean=fmean(r['nmse'] for r in group.values()),
                 soft_mean=fmean(r['soft_nmse'] for r in group.values()))
        if g['phase']=='test' and g['method'] in ('transfer','random'):
            contrast = pairs[key[:6]+key[8:]]
            assert g['method'] not in contrast
            contrast[g['method']] = (g,a)
    for contrast in pairs.values():
        if 'random' in contrast:
            x, control = contrast['random']
            y, transfer = contrast['transfer']
            assert all(x[k] == y[k] for k in COST)
            y['vs_random'] = paired(control, transfer)
    return output


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='*', type=Path, help='one or more complete metrics.jsonl files')
    ap.add_argument('--raw', type=Path, default=Path('docs/mosaic2/raw'))
    ap.add_argument('--out', type=Path)
    args = ap.parse_args()
    files = args.files or sorted(args.raw.glob('*/metrics.jsonl'))
    result = dict(groups=summarize(files))
    if (args.raw/'base').exists():
        result['baseline'] = baseline(args.raw/'base')
    data = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(data+'\n')
    else:
        print(data)


if __name__ == '__main__':
    main()
