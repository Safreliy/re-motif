"""Join verified scores into paired trajectories and inspect assignment integrity."""
from argparse import ArgumentParser
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

from . import orders
from .raw import check, history
from .stats import effects, MAIN, method_summary, REPEATS

PAIR_KEYS = ('head_sha', 'batch_sha', 'aug_sha', 'support_sha', 'probe', 'batch',
             'steps', 'n_candidates')


def group_rows(rows):
    """A data panel is homogeneous in phase, recipe, k and inner activation pair."""
    indexed = {}
    arch = set()
    for row in rows:
        family = 'L' if row['inner'] == 'identity' else 'N'
        mode = family + {'reset': 'R', 'cum': 'C'}[row['mode']]
        key = mode, row['seed'], row['order'], row['task']
        if family == 'N':
            arch.add(row['inner'])
        check(key not in indexed, f'duplicate job {key}')
        history(row)
        indexed[key] = row
    check(len(arch) == 1, 'expected one nonlinear recipe')
    return indexed


def match(first, other, keys):
    for key in keys:
        check(first[key] == other[key],
              f"{key} mismatched in {first['name']} and {other['name']}")


def verify(rows, seeds, order_ids, external):
    """Verify full data and budget pairing, T1 equality, and model hash succession."""
    check(len({(r['phase'], r.get('recipe'), r['k'], r['method']) for r in rows}) == 1,
          'heterogeneous input')
    dev = rows[0]['phase'] != 'test'
    seqs = [orders(dev)[o] for o in order_ids]
    indexed = group_rows(rows)
    needed = set()
    origins = {}
    for s in seeds:
        for o, seq in zip(order_ids, seqs):
            paired = {}
            for j, task in enumerate(seq+(['c10all'] if external else [])):
                for method in MAIN:
                    key = method, s, (-1 if method[1] == 'R' else o), task
                    check(key in indexed, f'missing {key}')
                    r = indexed[key]
                    needed.add(key)
                    if method == 'LR':
                        ref = r
                    match(ref, r, PAIR_KEYS)
                    for field in ('head_sha', 'aug_sha', 'batch_sha', 'support_sha',
                                  'pt_sha', 'parent_sha'):
                        check(len(r[field]) == 64, f'invalid {field}')
                    check(0 < r['bytes'] <= 2**21, f"memory cap exceeded {r['name']}")
                    if method[1] == 'R' or j == 0:
                        src = origins.setdefault((s, method[0]), r)
                        match(src, r, ('parent', 'parent_sha'))
                        if j == 0 and method[1] == 'C':
                            reset = indexed[(method[0]+'R', s, -1, task)]
                            match(reset, r, ('accuracy', 'predictions', 'choice', 'proposals_sha'))
                    else:
                        prev = paired[method]
                        check(r['parent_sha'] == prev['pt_sha'] and r['parent'] == prev['name'],
                              f"broken chain {r['name']}")
                    paired[method] = r
    check(needed == indexed.keys(), f'unexpected jobs {indexed.keys()-needed}')
    return indexed, seqs


def tensor(rows, seqs, seeds, order_ids, method, external=False):
    """Assemble reusable reset rows without treating repetitions as new seeds."""
    z = len(rows[next(iter(rows))]['steps'])
    length = 1 if external else len(seqs[0])
    shape = (len(seeds), len(order_ids), length)
    matrix = np.full(shape+(length,), np.nan)
    curves, times = [np.empty(shape+(z,)) for _ in range(2)]
    byte, grow = [np.empty(shape) for _ in range(2)]
    for i, s in enumerate(seeds):
        for h, o in enumerate(order_ids):
            seq = ['c10all'] if external else seqs[h]
            for j, task in enumerate(seq):
                reset = method[1] == 'R'
                row = rows[method, s, -1 if reset else o, task]
                curves[i, h, j] = row['accuracy']
                times[i, h, j] = row['times']
                prev_size = byte[i, h, j-1] if j and reset else 0
                byte[i, h, j] = prev_size+row['bytes']
                grow[i, h, j] = float(row['choice'] >= 0)
                expected = [task] if reset else seq[:j+1]
                check(set(row['matrix']) == set(expected), 'incomplete matrix')
                if reset:
                    matrix[i, h, j:, j] = row['matrix'][task]
                else:
                    matrix[i, h, j, :j+1] = [row['matrix'][t] for t in expected]
    return dict(probe=curves[..., 0], adapt=curves[..., -1], matrix=matrix,
                curves=curves, times=times, bytes=byte, grow=grow)


def curves_summary(score, steps, budget):
    curve, times = score['curves'], score['times']
    allowed = times <= budget[..., None]
    reached = allowed.any(axis=-1)
    # Drop a cell jointly if the shared budget did not cover all four probes.
    common = budget >= 0
    check(np.array_equal(common, reached), 'unmatched time mask')
    idx = np.maximum(allowed.sum(axis=-1)-1, 0)
    eq = np.take_along_axis(curve, idx[..., None], axis=-1)[..., 0]
    tm = np.take_along_axis(times, idx[..., None], axis=-1)[..., 0]
    mean = lambda v: float(v[common].mean()) if common.any() else None
    out = dict(curve=[dict(step=step, mean=float(a.mean()), seconds=float(t.mean()))
                      for step, a, t in zip(steps, curve.T, times.T)],
               equal_time=dict(coverage=float(common.mean()), budget=mean(budget),
                               seconds=mean(tm), accuracy=mean(eq), steps=mean(np.asarray(steps)[idx])),
               bytes_position=score['bytes'].mean(axis=(0, 1)).tolist(),
               acceptance=score['grow'].mean(axis=(0, 1)).tolist(), thresholds={})
    for threshold in (40, 50):
        passes = curve >= threshold
        valid = passes.any(axis=-1)
        first = np.asarray(steps)[passes.argmax(axis=-1)]
        out['thresholds'][str(threshold)] = dict(
            fraction=float(valid.mean()),
            mean_step_hit=float(first[valid].mean()) if valid.any() else None,
            by_step=np.maximum.accumulate(passes, axis=-1).mean(axis=(0, 1, 2)).tolist())
    return out


def summarize(rows, seeds, order_ids, *, external=False, repeats=REPEATS):
    indexed, seqs = verify(rows, seeds, order_ids, external)
    out = {}
    for ext in ([False, True] if external else [False]):
        scores = {m: tensor(indexed, seqs, seeds, order_ids, m, ext) for m in MAIN}
        budget = np.minimum.reduce([s['times'][..., -1] for s in scores.values()])
        for s in scores.values():
            budget[s['times'][..., 0] > budget] = -1
        methods = {}
        for method, score in scores.items():
            methods[method] = method_summary(score, ext)
            methods[method].update(curves_summary(score, rows[0]['steps'], budget))
        out['c10all' if ext else 'c100'] = dict(
            methods=methods, effects=effects(scores, seqs, external=ext, repeats=repeats),
            seeds=seeds, orders=order_ids, sequences=seqs,
            k=rows[0]['k'], method=rows[0]['method'], phase=rows[0]['phase'],
            probe_steps=rows[0]['probe'], batch=rows[0]['batch'],
            candidates=rows[0]['n_candidates'])
    return out


def read_rows(files):
    for path in files:
        opener = gzip.open if path.suffix == '.gz' else open
        with opener(path, 'rt', encoding='utf8') as fh:
            for line in fh:
                yield json.loads(line)


def validation(rows):
    groups = defaultdict(list)
    for row in rows:
        check(row['phase'] in ('hold', 'confirm'), 'no validation on test')
        groups[row.get('recipe', 0)].append(row)
    table = {}
    for recipe, block in sorted(groups.items()):
        seeds = sorted({r['seed'] for r in block})
        result = summarize(block, seeds, [0, 1], repeats=1000)['c100']
        methods = result['methods']
        table[recipe] = dict(
            seeds=seeds, phase=block[0]['phase'], k=block[0]['k'],
            average=np.mean([v['adapt'] for v in methods.values()]),
            forgetting=np.mean([methods[m]['forget'] for m in ('LC', 'NC')]),
            seconds=np.mean([v['curve'][-1]['seconds'] for v in methods.values()]),
            methods={m: {k: v[k] for k in ('probe', 'adapt', 'forget', 'final')}
                     for m, v in methods.items()},
            accepted=sum(r["choice"] >= 0 for r in block), jobs=len(block),
            candidates=sum(r["n_candidates"] for r in block),
            effects={k: dict(mean=v['mean'], by_order=v['by_order'], by_seed=v['by_seed'])
                     for k, v in result['effects'].items()})
    return table


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('scores', nargs='+', type=Path)
    args = parser.parse_args()
    rows = list(read_rows(args.scores))
    print(json.dumps(validation(rows), allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
