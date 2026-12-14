"""Check frozen banks, matched initialization, layouts and predictions without torch."""
import argparse
import json
from pathlib import Path
from itertools import combinations, product
from collections import Counter

import numpy as np

from .tasks import inputs


def medoid_bank(b):
    """Brute force over pairs of observed values, independently for each position."""
    pairs = []
    for column in np.asarray(b).reshape(16, 4).T:
        vals = sorted(column.tolist())
        _, pair = min((sum(min(abs(x-lo), abs(x-hi)) for x in vals), (lo, hi))
                      for lo, hi in combinations(vals, 2))
        pairs.append(pair)
    return np.array(list(product(*pairs))).reshape(1, 16, 2, 2)


def check_macro(c, src, initial):
    counts = Counter((i, j) for task in src['layout'] for row in task
                     for i, j in zip(row, row[1:]))
    ranking = sorted(product(range(16), repeat=2), key=lambda pair: (-counts[pair], pair))
    table = np.array(ranking[:16])
    np.testing.assert_array_equal(table, c['table'])
    np.testing.assert_array_equal(initial[..., ::2], c['initial_addresses'])
    for prefix in ('initial_', ''):
        addr = np.asarray(c[prefix+'addresses'])
        assert addr.shape == (16, 4, 8) and 0 <= addr.min() and addr.max() < 16
        full = np.concatenate([table[addr[..., :-1]].reshape(16, 4, 14),
                               addr[..., -1:]], axis=-1)
        np.testing.assert_array_equal(full, c[prefix+'layout'])


def forward(c, x=None):
    w = c['width']
    if x is None:
        x = inputs(c['split'], w, 0, c['n'])[1]
    x = x.astype(float)
    if c['method'] == 'mlp':
        return np.tanh(np.tanh(x @ np.array(c['w1'])) @ np.array(c['w2']))
    if c['method'] == 'untied':
        weights = np.asarray(c['weights'])
    else:
        ids = np.asarray(c['layout'])
        b = np.asarray(c['bank'])
        assert ids.dtype.kind in 'iu' and ids.min() >= 0 and ids.max() < c['k']
        if c['method'] == 'split':
            weights = b[0].reshape(-1, 4)[ids, np.arange(4)].reshape(*ids.shape[:-1], 2, 2)
        elif len(b) == 1:
            weights = b[0][ids]
        else:
            weights = b[np.arange(len(x))[:, None, None], ids]
    assert weights.shape[:2] == (len(x), c['depth'])
    for t, tiles in enumerate(weights.transpose(1, 0, 2, 3, 4)):
        if c['geometry'] == 'A':
            pairs = [(i, i) for i in range(t % 2, w, 2)]
        elif c['geometry'] == 'B':
            pairs = [(i, i) for i in range(w-1)]
        else:
            pairs = [(i, j) for i in range(0, w, 2) for j in range(0, w, 2)]
        assert len(pairs) == tiles.shape[1]
        mat = np.zeros((len(x), w, w))
        count = np.zeros(w)
        for h, (i, j) in enumerate(pairs):
            for di in (0, 1):
                count[(i+di) % w] += 1
                for dj in (0, 1):
                    mat[:, (j+dj) % w, (i+di) % w] += tiles[:, h, di, dj]
        if c['norm']:
            mat /= np.sqrt(count)
        x = np.tanh(x @ mat)
    return x


def check(paths):
    sources, starts, diagnostics = {}, {}, {}
    for log in paths:
        names = {json.loads(line)['checkpoint'] for line in log.read_text().splitlines()}
        for name in sorted(names):
            c = json.loads((log.parent / name).read_text())
            m = c['method']
            key = c['geometry'], c['k'], c['seed']
            if m == 'source':
                assert key not in sources
                sources[key] = c
                assert len(c['bank']) == 1
                assert len({str(row) for row in c['layout']}) == len(c['layout'])
            if m in ('transfer', 'random', 'split', 'shuffle', 'rnd_rms', 'medoids', 'macro'):
                assert c['initial_bank'] == c['bank']
                src = sources[key]
                if m in ('transfer', 'split', 'macro'):
                    assert c['bank'] == src['bank']
                if m == 'random':
                    assert c['bank'] == src['initial_bank']
                if m == 'shuffle':
                    assert c['bank'] != src['bank']
                    np.testing.assert_array_equal(np.sort(c['bank'], axis=1),
                                                  np.sort(src['bank'], axis=1))
                if m == 'medoids':
                    np.testing.assert_array_equal(c['bank'], medoid_bank(src['bank']))
                if m == 'rnd_rms':
                    init = np.asarray(src['initial_bank'])
                    target = np.asarray(src['bank'])
                    np.testing.assert_allclose(c['bank'], init*np.linalg.norm(target)/np.linalg.norm(init),
                                               rtol=1e-6)
            if m == 'fixed':
                assert c['initial_layout'] == c['layout']
            if m not in ('source', 'mlp', 'untied'):
                a = np.array(c['initial_layout'])
                if m == 'split':
                    assert np.all(a == a[..., :1])
                    a = a[..., 0]
                pair = key + (c['width'], c['depth'], c['split'], c['n'])
                if m == 'macro':
                    check_macro(c, src, starts[pair])
                else:
                    np.testing.assert_array_equal(starts.setdefault(pair, a), a)
            expected_steps = 600 if m == 'source' else 1200 if c['n'] == 1024 else 200
            assert c['steps'] == expected_steps and c['norm']
            with np.load(log.parent / c['pred_file'], allow_pickle=False) as data:
                pred = data['pred']
            y = forward(c)
            assert pred.shape == y.shape
            err = float(np.max(np.abs(y-pred)))
            if not err < 1.e-4:
                raise ValueError(f'{name}: max prediction error {err}')
            diagnostics[name] = dict(max_error=err, odd_residual=c['odd_residual'])
    return dict(checkpoints=len(diagnostics), banks=len(sources), pairs=len(starts),
                max_error=max(d['max_error'] for d in diagnostics.values()),
                max_odd_residual=max(d['odd_residual'] for d in diagnostics.values()),
                details=diagnostics)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('logs', nargs='+', type=Path,
                    help='metrics.jsonl files, provide source runs before extension runs')
    print(json.dumps(check(ap.parse_args().logs), indent=2))
