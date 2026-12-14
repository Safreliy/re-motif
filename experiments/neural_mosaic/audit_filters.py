"""Extra controls only. Pass the runs_gpu directory, not an individual log."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from .analyze import FIELDS, summarize, targets
from .audit_checkpoints import forward
from .filters import NAMES, data, transform
from .tasks import inputs


def independent(x):
    """Reference with sorting and direct convolution, in output order."""
    z = x.astype(float)
    out = np.empty_like(z)
    for i, r in enumerate([1, 2]):
        padded = np.pad(z[i], ((0, 0), (r, r)))
        for j in range(x.shape[-1]):
            out[i, :, j] = np.sort(padded[:, j:j+2*r+1], axis=1)[:, r]
    g = np.exp(-np.array([2., .5, 0., .5, 2.]))
    for i, kernel in enumerate(([1/3]*3, g/g.sum(), [.5, 0., -.5], [.25, -.5, .25]), 2):
        for j, row in enumerate(z[i]):
            out[i, j] = np.convolve(row, kernel, 'same')
    return out.astype(np.float32)


def audit_data():
    x, y, xe, ye = data()
    seen = set()
    for s, n in [('source', 256), ('val', 1024), ('test', 128), ('irregular', 128)]:
        for a in inputs(s, n=n):
            seen.update(row.tobytes() for row in a.reshape(-1, 16))
    for a, b in [(x, y), (xe, ye)]:
        np.testing.assert_allclose(b, independent(a), atol=1.e-7)
        np.testing.assert_array_equal(transform(-a), -b)
        assert np.max(np.abs(b)) <= 1
        for row in a.reshape(-1, 16):
            assert row.tobytes() not in seen
            seen.add(row.tobytes())
    return xe, independent(xe).astype(float)


def run(root):
    xe, ye = audit_data()
    groups = defaultdict(dict)
    init = {}
    scores = {}
    max_pred_error = max_log_error = 0.
    hashes = {}
    for folder in ('main', 'final'):
        log = root / folder / 'metrics.jsonl'
        hashes[folder] = hashlib.sha256(log.read_bytes()).hexdigest()
        for row in map(json.loads, log.read_text().splitlines()):
            m, s, p = row['method'], row['seed'], row['program']
            if folder == 'main' and m not in ('transfer', 'random'):
                continue
            key = tuple(row[k] for k in FIELDS)
            assert key[:5] == ('B', 16, 16, 4, 32)
            split = row['split']
            path = log.parent / row['checkpoint']
            if path not in scores:
                c = json.loads(path.read_text())
                assert c['norm'] and c['steps'] == 200
                assert all(c[k] == row[k] for k in (*FIELDS, 'seed', 'method', 'pred_file'))
                if m in ('transfer', 'random', 'half'):
                    src = root / 'main' / f'B16_{s}_source_16_4_256_source.json'
                    model = json.loads(src.read_text())
                    base = model['bank' if m == 'transfer' else 'initial_bank']
                    expected = np.array(base)*(.5 if m == 'half' else 1.)
                    assert c['initial_bank'] == c['bank']
                    np.testing.assert_array_equal(c['bank'], expected)
                    start = init.setdefault((s, split), c['initial_layout'])
                    assert start == c['initial_layout']
                with np.load(log.parent / row['pred_file'], allow_pickle=False) as archive:
                    pred = archive['pred'].astype(float)
                x, y = (xe, ye) if split == 'filters' else (None, targets('test', 16))
                replay = forward(c, x)
                assert pred.shape == y.shape == replay.shape
                err = float(np.max(np.abs(pred-replay)))
                assert err < 1.e-4
                max_pred_error = max(max_pred_error, err)
                scores[path] = np.sum((pred-y)**2, axis=(1, 2)) / np.sum(y*y, axis=(1, 2))
            score = float(scores[path][p])
            assert np.isclose(score, row['nmse'], rtol=1.e-5, atol=1.e-7)
            max_log_error = max(max_log_error, abs(score-row['nmse']))
            assert (m, s, p) not in groups[key]
            groups[key][m, s, p] = score
    assert len(scores) == 40 and len(groups) == 2
    result = []
    for key, records in sorted(groups.items()):
        g = summarize(key, records, len(NAMES) if key[-1] == 'filters' else 16)
        expected = {'half', 'transfer', 'random'}
        if key[-1] == 'filters':
            expected.update(['untied', 'mlp'])
        assert set(g['methods']) == expected and g['seeds'] == list(range(2, 7))
        result.append(g)
    return dict(filter_names=NAMES, groups=result, sha256=hashes, max_pred_error=max_pred_error,
                max_log_error=max_log_error, checkpoints=len(scores), rows=sum(map(len, groups.values())))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    print(json.dumps(run(parser.parse_args().root), indent=2, allow_nan=False))
