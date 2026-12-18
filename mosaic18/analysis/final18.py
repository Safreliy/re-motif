"""Paired percentile bootstrap over documents, conditional on the six fits."""
import argparse
import json
from pathlib import Path

import numpy as np

from mosaic18.eval.validate import unpack
from .freeze18 import SEEDS


def summarize(result, frozen):
    if result['split'] != 'sealed' or len(result['contrasts']) != 1:
        raise ValueError('Expected one preregistered sealed contrast')
    contrast = result['contrasts'][0]
    if any(contrast[k] != frozen[k] for k in ('baseline', 'candidate', 'pairs')):
        raise ValueError('Contrast differs from frozen pairs')
    pairs = contrast['pairs']
    if set(pairs) != set(map(str, SEEDS)) or any(len(ids) != 2 for ids in pairs.values()):
        raise ValueError('Three complete pairs required')
    ids = {name for pair in pairs.values() for name in pair}
    if len(ids) != 6 or ids != set(result['scores']):
        raise ValueError('Missing, duplicate or extraneous scores')
    counts = None
    rows = []
    for seed in SEEDS:
        losses = []
        for name in pairs[str(seed)]:
            n, loss = unpack(result['scores'][name], result['split'])
            if counts is not None and not np.array_equal(counts, n):
                raise ValueError('Document lengths do not match')
            counts = n
            losses.append(loss)
        rows.append(losses)
    data = np.asarray(rows, dtype=np.float64)
    data = np.concatenate([data, data.mean(axis=0, keepdims=True)])
    diff = data[:, 1] - data[:, 0]
    change = 100 * np.expm1(diff.sum(axis=1) / counts.sum())
    rng = np.random.Generator(np.random.PCG64(180718))
    samples = np.empty((10000, len(data)))
    for start in range(0, 10000, 250):
        idx = rng.integers(len(counts), size=(250, len(counts)))
        samples[start:start+250] = diff[:, idx].sum(axis=-1).T / counts[idx].sum(axis=1)[:, None]
    lo, hi = np.percentile(100 * np.expm1(samples), [2.5, 97.5], axis=0)
    output = []
    for i, seed in enumerate([*SEEDS, 'all']):
        base, candidate = np.exp(data[i].sum(axis=1) / counts.sum())
        output.append(dict(seed=seed, ppl_base=base, ppl_candidate=candidate,
                           delta_pct=change[i], lo_pct=lo[i], hi_pct=hi[i]))
    thresholds = {str(t): dict(point_met=bool(change[-1] <= -t),
                               ci_includes=bool(lo[-1] <= -t <= hi[-1]),
                               upper_bound_met=bool(hi[-1] <= -t)) for t in (5, 10)}
    return dict(contrast=contrast, manifest_sha256=result['manifest_sha256'],
                split=result['split'], docs=len(counts), tokens_per_fit=int(counts.sum()),
                rows=output, seed_sd_pct=change[:-1].std(ddof=1), thresholds=thresholds,
                bootstrap=dict(draws=10000, rng='PCG64', seed=180718, unit='document'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('result', type=Path)
    parser.add_argument('freeze', type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.result.read_bytes()),
                               json.loads(args.freeze.read_bytes())), indent=2, allow_nan=False))
