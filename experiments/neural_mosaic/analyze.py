"""Independent re-scoring from exported predictions and crossed bootstrap."""
import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

from .tasks import PROGRAMS, coefficients, inputs

FIELDS = ('geometry', 'k', 'width', 'depth', 'n', 'split')


@lru_cache(None)
def targets(split, width):
    """Recreate finite differences using sliding windows in float64."""
    _, x = inputs(split, width)
    z = x.astype(float)
    for a in coefficients(split, width).transpose(1, 0, 2, 3):
        padded = np.pad(z, ((0, 0), (0, 0), (1, 1)))
        windows = np.lib.stride_tricks.sliding_window_view(padded, 3, axis=2)
        v = (windows * a[:, None]).sum(axis=-1)
        z = v / np.hypot(v, 1.)
    return z.astype(np.float32).astype(float)


def resample(shape):
    s, p = shape
    rng = np.random.Generator(np.random.PCG64(91273))
    return (rng.integers(s, size=(20000, s, 1)),
            rng.integers(p, size=(20000, 1, p)))


def paired(control, transfer):
    """Positive effects favor transfer. Resample whole rows and columns."""
    if control.shape != transfer.shape or control.ndim != 2:
        raise ValueError("Need two matched seed-by-program matrices")
    ri, ci = resample(control.shape)
    diff = control - transfer
    d = diff[ri, ci].mean(axis=(1, 2))
    b = control[ri, ci].mean(axis=(1, 2))
    if np.any(b <= 0):
        raise ValueError("Undefined ratio in bootstrap")
    return dict(delta=float(diff.mean()), relative=float(diff.mean()/control.mean()),
                ci_delta=np.quantile(d, [.025, .975]).tolist(),
                ci_relative=np.quantile(d/b, [.025, .975]).tolist(),
                wins=int((diff > 0).sum()),
                by_seed=diff.mean(axis=1).tolist(), by_program=diff.mean(axis=0).tolist())


def summarize(key, records, n_programs=None):
    group = dict(zip(FIELDS, key))
    methods = sorted(set(m for m, s, p in records))
    seeds = sorted(set(s for m, s, p in records))
    programs = range(n_programs or len(PROGRAMS[group['split']]))
    table = {}
    for m in methods:
        try:
            table[m] = np.array([[records[m, s, p] for p in programs] for s in seeds])
        except KeyError as e:
            raise ValueError(f"Incomplete group {key}, missing {e}") from e
    if len(records) != len(methods)*len(seeds)*len(programs):
        raise ValueError(f"Unexpected program id in {key}")
    group.update(seeds=seeds, methods={}, contrasts={})
    for m, a in table.items():
        group['methods'][m] = dict(mean=float(a.mean()), cells=a.tolist(),
                                     by_seed=a.mean(axis=1).tolist(),
                                     by_program=a.mean(axis=0).tolist())
        if 'transfer' in table and m != 'transfer':
            group['contrasts'][m] = paired(a, table['transfer'])
    return group


def additional(result):
    main = {g['geometry']: g for g in result['groups']
            if (g['k'], g['width'], g['depth'], g['n'], g['split']) == (16, 16, 4, 32, 'test')}
    if not main:
        return result

    def values(geo, method):
        if main[geo]['seeds'] != list(range(2, 7)):
            raise ValueError(f'Unexpected main seeds {geo}')
        return np.array(main[geo]['methods'][method]['cells'])

    result['topology'] = {
        geo: {m: paired(values(geo, m), values('B', m)) for m in ['transfer', 'random']}
        for geo in ('A', 'C') if geo in main
    }
    for g in result['groups']:
        if (g['geometry'], g['width'], g['n'], g['split']) == ('B', 32, 32, 'test'):
            if g['seeds'] != main['B']['seeds']:
                raise ValueError('Unmatched seed order across widths')
            result['width32_minus_16'] = {
                m: paired(np.asarray(v['cells']), values('B', m)) for m, v in g['methods'].items()
            }
    if 'rnd_rms' in main['B']['methods']:
        base = values('B', 'transfer')
        full = values('B', 'random') - base
        left = values('B', 'rnd_rms') - base
        ids = resample(full.shape)
        den = full[ids].mean(axis=(1, 2))
        if np.any(den <= 0):
            raise ValueError("Bootstrap ratio unstable: denominator crosses zero")
        ratio = left[ids].mean(axis=(1, 2)) / den
        result['rms_retained'] = dict(fraction=float(left.mean()/full.mean()),
                                      ci_fraction=np.quantile(ratio, [.025, .975]).tolist())
    return result


def analyze(paths):
    groups = defaultdict(dict)
    checksums = {}
    worst = 0.
    scores = {}
    for path in paths:
        checksums[path.parent.name + "/" + path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        for line in path.read_text().splitlines():
            row = json.loads(line)
            key = tuple(row[f] for f in FIELDS)
            cell = row['method'], row['seed'], row['program']
            if cell in groups[key]:
                raise ValueError(f"Duplicate {key} {cell}")
            archive = path.parent / row['pred_file']
            tag = archive, row['split'], row['width']
            if tag not in scores:
                y = targets(*tag[1:])
                with np.load(archive, allow_pickle=False) as data:
                    pred = data['pred'].astype(float)
                if pred.shape != y.shape or not np.isfinite(pred).all():
                    raise ValueError(f"Invalid predictions in {archive}")
                scores[tag] = np.sum((pred-y)**2, (1, 2)) / np.sum(y*y, (1, 2))
            nmse = float(scores[tag][row['program']])
            if not np.isclose(nmse, row['nmse'], rtol=1e-5, atol=1e-7):
                raise ValueError(f"Mismatch {key} {cell}: {nmse} vs {row['nmse']}")
            worst = max(worst, abs(nmse-row['nmse']))
            groups[key][cell] = nmse
    if not groups:
        raise ValueError("No rows")
    return additional(dict(sha256=checksums, rows=sum(map(len, groups.values())),
                prediction_files=len(scores), max_abs_error=worst,
                groups=[summarize(k, g) for k, g in sorted(groups.items())]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    result = analyze(parser.parse_args().logs)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
