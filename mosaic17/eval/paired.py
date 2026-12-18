"""Reduce paired results. Bootstrap documents conditional on trained weights."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

TOTALS = {'dev': (60, 321863), 'sealed': (128, 690241)}


def unpack(stats, split):
    docs = stats['docs']
    size, total = TOTALS[split]
    if len(docs) != size or any(
        type(d['doc_id']) is not int or d['doc_id'] != i or
        type(d['tokens']) is not int or d['tokens'] < 1 or
        not math.isfinite(d['nll_sum']) or d['nll_sum'] < 0
        for i, d in enumerate(docs)
    ):
        raise ValueError('Invalid document records')
    n = np.array([d['tokens'] for d in docs], dtype=np.int64)
    loss = np.array([d['nll_sum'] for d in docs], dtype=np.float64)
    if stats['tokens'] != total or not math.isclose(stats['nll_sum'], loss.sum(), rel_tol=1e-10):
        raise ValueError('Aggregate mismatch')
    if n.sum() != total or not math.isclose(
        math.exp(loss.sum()/total), stats['ppl'], rel_tol=1e-8
    ):
        raise ValueError('Wrong token count or inconsistent PPL')
    return n, loss


def contrast(split, baseline, candidate, pairs):
    if not pairs or baseline == candidate:
        raise ValueError('Need distinct models and matched seeds')
    n = None
    rows = []
    for seed in sorted(pairs):
        if len(pairs[seed]) != 2:
            raise ValueError('Expected exactly two scores per pair')
        losses = []
        for stats in pairs[seed]:
            counts, loss = unpack(stats, split)
            if n is not None and not np.array_equal(n, counts):
                raise ValueError('Unpaired documents')
            n = counts
            losses.append(loss)
        rows.append(losses)
    # Averaging sums across matched seeds is equivalent to pooling targets.
    data = np.array(rows)
    data = np.concatenate((data, data.mean(axis=0, keepdims=True)))
    diff = data[:, 1] - data[:, 0]
    change = 100*np.expm1(diff.sum(axis=1)/n.sum())
    rng = np.random.Generator(np.random.PCG64(170717))
    samples = np.empty((10000, len(data)))
    for start in range(0, 10000, 250):
        ids = rng.integers(len(n), size=(250, len(n)))
        samples[start:start+250] = diff[:, ids].sum(axis=-1).T/n[ids].sum(axis=1)[:, None]
    lo, hi = np.percentile(100*np.expm1(samples), [2.5, 97.5], axis=0)
    for i, seed in enumerate([*sorted(pairs), 'all']):
        p, q = np.exp(data[i].sum(axis=1)/n.sum())
        pooled = seed == 'all'
        yield dict(split=split, baseline=baseline, candidate=candidate, seed=seed,
                   docs=len(n), tokens=int(n.sum())*(len(pairs) if pooled else 1),
                   ppl_base=p, ppl_candidate=q, delta_pct=change[i],
                   lo_pct=lo[i], hi_pct=hi[i],
                   seed_sd_pct=change[:-1].std(ddof=1) if pooled and len(pairs)>1 else '')


def reduce(result):
    scores = result['scores']
    for c in result['contrasts']:
        pairs = {int(k): [scores[a], scores[b]] for k, (a, b) in c['pairs'].items()}
        yield from contrast(result['split'], c['baseline'], c['candidate'], pairs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('results', nargs='+', type=Path)
    args = parser.parse_args()
    rows = [r for path in args.results for r in reduce(json.loads(path.read_bytes()))]
    with args.output.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
