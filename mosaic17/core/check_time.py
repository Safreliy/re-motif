"""Audit the paired 420-second runs using only logged observations and dev."""
import argparse
import math
from pathlib import Path
import json

import numpy as np

from core.check_pairs import EXPECTED, VARIANTS, check_dev, read, require


def audit(folder, variant):
    cfg = read(folder / 'args.json')
    result = read(folder / 'result.json')
    for key, value in dict(seconds=420, variant=variant, seed=170701, lr=.00075,
                           steps=8192, batch=16, context=512, eval_every=0,
                           stop_at=0, dev_docs=0, device='cuda').items():
        require(cfg[key] == value, (folder, key))
    require(result['files'] == EXPECTED and result['params'] == VARIANTS[variant], folder)
    require(result['budget_met'] and result['tokens'] == result['step']*8192, folder)
    rows = [json.loads(s) for s in (folder/'metrics.jsonl').read_text().splitlines()]
    expected = [1, *range(cfg['log_every'], result['step'], cfg['log_every']), result['step']]
    require([r['step'] for r in rows] == expected, folder)
    previous = 0
    for row in rows:
        end = row['seconds']
        require(previous < end and previous < 420, row)
        require(math.isclose(row['tok_s']*end, row['step']*8192), row)
        # Only every 32nd step is logged. Invert both LR branches and check
        # that the inferred preceding step ended inside the recorded interval.
        ratio = row['lr']/cfg['lr']
        require(0 < ratio <= 1, row)
        candidates = [.05*ratio - 1/cfg['steps']]
        if ratio >= .1:
            candidates.append(.05+.95*math.acos(max(-1.,(ratio-.55)/.45))/math.pi)
        if ratio == 1:
            candidates.append(max(previous/420, .05-1/cfg['steps']))
        require(any(previous-1e-8 <= 420*f < min(420,end) for f in candidates), row)
        if row['step'] == 1:
            require(math.isclose(candidates[0], 0, abs_tol=1e-12), row)
        previous = end
    require(previous == result['seconds'] and previous >= 420, folder)
    check_dev(result['dev'], folder)
    print(variant, len(rows), 'records', result['step'], 'steps', result['tokens'],
          'targets', previous, 'train seconds', result['wall_seconds'], 'wall',
          result['dev']['ppl'], 'dev PPL')
    return result['dev']['docs']


def compare(root):
    n = audit(root/'n_420', 'narrow')
    m = audit(root/'m_420', 'bank:matrix_gate')
    require(all(a['tokens'] == b['tokens'] for a,b in zip(n,m)), 'dev length mismatch')
    counts = np.array([a['tokens'] for a in n])
    diff = np.array([b['nll_sum']-a['nll_sum'] for a,b in zip(n,m)])
    rng = np.random.Generator(np.random.PCG64(170717))
    samples = rng.integers(len(n), size=(10000,len(n)))
    deltas = np.expm1(diff[samples].sum(1)/counts[samples].sum(1))*100
    print('dev delta %', 100*math.expm1(diff.sum()/counts.sum()),
          'paired document interval', np.percentile(deltas, [2.5,97.5]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    compare(parser.parse_args().root)
