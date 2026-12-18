"""Offline independent check of the single evaluation and bootstrap by frequency weights."""
import argparse
import json
import numpy as np
from pathlib import Path
from .final import read, require, digest
from .verify import verify

WEIGHTS = '726148de307b4bb40a42e08d53f843c40b67fa990777ce1b7b01b493bd471aa7'


def close(root):
    source = read(Path(__file__).with_name('selection_audit.json'))
    verify(root, source['freeze_sha256'], WEIGHTS, sealed=True)
    events = list(map(json.loads, (root/'worker.jsonl').read_bytes().splitlines()))
    starts = [e for e in events if 'sealed' in e.get('start', {}).get('args', [])]
    ends = [e for e in events if e.get('end') == 'eval_sealed']
    dev = [e for e in events if e.get('end') == 'eval_dev']
    require(len(starts) == len(ends) == len(dev) == 1 and
            dev[0]['code'] == ends[0]['code'] == 0 and
            dev[0]['t'] < starts[0]['t'] < ends[0]['t'], 'worker chronology')
    pids = {e['pid'] for e in events if e.get('active') == 'eval_sealed'}
    require(len(pids) == 1, 'worker PID')
    paired = list(read(root/'freeze.json')['pairs'].values())
    ids = [i for pair in paired for i in pair]
    stdout = (root/'stdout/eval_sealed.txt').read_text().splitlines()
    require([line for line in stdout if line.startswith('sealed ')] ==
            [f'sealed {i} verified' for i in ids], 'model coverage')
    dev_scores = read(root/'dev-result.json')['scores']
    require(all(dev_scores[i] == read(root/i/'result.json')['dev'] for i in ids), 'dev exact')
    scores = read(root/'sealed-result.json')['scores']
    counts = np.array([doc['tokens'] for doc in scores[ids[0]]['docs']])
    losses = np.array([[doc['nll_sum'] for doc in scores[i]['docs']] for i in ids])
    stats = losses.sum(1).reshape(3, 2) / counts.sum()
    effect = 100*np.expm1(stats[:,1]-stats[:,0])
    indices = np.random.default_rng(180718).integers(128, size=(10000,128))
    freq = np.stack([np.bincount(row, minlength=128) for row in indices])
    totals = freq @ losses.T
    pooled = totals.reshape(-1,3,2).mean(1)/(freq @ counts)[:,None]
    delta = 100*np.expm1(pooled[:,1]-pooled[:,0])
    digest_map = {f:digest(root/f) for f in ('freeze.json','weights-manifest.json',
                  'dev-result.json','sealed-started.json','sealed-result.json')}
    return dict(sha256=digest_map, exact_dev_documents=360, sealed_worker_pid=pids.pop(),
                targets_per_model=int(counts.sum()), ids=ids,
                ppl_dense_bank=np.exp(stats.mean(0)).tolist(), per_pair_pct=effect.tolist(),
                effect_pct=float(100*np.expm1((stats[:,1]-stats[:,0]).mean())),
                seed_sd_pp=float(effect.std(ddof=1)), bootstrap_seed=180718, draws=len(freq),
                document_ci95_pct=np.quantile(delta,[.025,.975]).tolist())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('runs', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    result = close(args.runs)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf8')
