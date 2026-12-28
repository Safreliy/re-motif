"""Audit all task cells and report pair-matched, equally weighted relative errors."""
import itertools
import json
import math
from pathlib import Path
from statistics import mean


def verify(path):
    report = json.loads(path.read_text(encoding='utf8'))
    rows = report['rows']
    keys = {(layer, i, j, n) for layer in (6, 14, 23) for i in range(2,6)
            for j in range(2,6) for n in (0,4,16)}
    assert len(keys) == len(rows) == 144
    constant = {}
    for r in rows:
        i, j = r['pair']
        key = (r['layer'], i, j, r['support'])
        keys.remove(key)
        assert (j-i) % 4 == r['shift']
        a = r['error']
        assert a['none'] == 1 and all(math.isfinite(v) and v >= 0 for v in a.values())
        assert constant.setdefault(key[:3], (a['factor'], a['mean'])) == (a['factor'], a['mean'])
    assert not keys
    assert report['bank_bytes'] == 110592 and report['link_bytes'] == 24
    for n in (0,4,16):
        selected = [r for r in rows if r['support']==n]
        for name, value in report[f'macro_{n}'].items():
            assert math.isclose(mean(r['error'][name] for r in selected), value)
    for layer, shot in itertools.product((6,14,23,None), (4,16)):
        a = [r['error'] for r in rows if r['support']==shot and layer in (None,r['layer'])]
        print(layer or 'all', shot, len(a), ' / '.join(
            f'{k} {mean(x[k] for x in a):.6f}' for k in a[0]))
        if layer is None:
            for k in ('none','mean','factor','links','private','donor'):
                print(k, sum(x['factor_links']<x[k] for x in a), 'wins of',len(a))


if __name__=='__main__':
    verify(Path(__file__).with_name('results.json'))
