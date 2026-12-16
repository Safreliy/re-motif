"""Paired terminal NLL comparison. Inputs are lists of XIV metrics.jsonl files."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, stdev

import numpy as np
if __package__:
    from .graphs import verify
else:
    from graphs import verify

TRAIN_POSITIONS = 40250412
MAIN = (101, 113, 127, 139, 151, 163)
# t_(0.975, df), rounded to six decimals. No scipy required on the audit host.
CRITICAL = (None, 12.706205, 4.302653, 3.182446, 2.776445, 2.570582,
            2.446912, 2.364624, 2.306004, 2.262157, 2.228139,
            2.200985, 2.178813, 2.160369, 2.144787, 2.131450,
            2.119905, 2.109816, 2.100922, 2.093024, 2.085963,
            2.079614, 2.073873, 2.068658, 2.063899, 2.059539,
            2.055529, 2.051831, 2.048407, 2.045230, 2.042272)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def near(x, y):
    require(math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-10), f'{x} != {y}')


def evaluation(row):
    docs = row['docs']
    require(docs and [d['id'] for d in docs] == list(range(len(docs))), 'doc order')
    for doc in docs:
        require(type(doc['n_tokens']) is int and doc['n_tokens'] > 0, 'doc length')
        require(math.isfinite(doc['nll_sum']) and doc['nll_sum'] >= 0, 'doc NLL')
    count = sum(d['n_tokens'] for d in docs)
    nll = math.fsum(d['nll_sum'] for d in docs)
    require(count == row['n_tokens'], 'target count')
    near(nll, row['nll_sum'])
    near(math.exp(nll / count), row['ppl'])
    return nll / count


def check_trace(dev, end, cfg):
    """XIII timed schedule evaluated at previous synchronized step boundary."""
    wall = cfg['wall_s']
    trace = dev['trace']
    require(len(trace) == end['step'] and trace, 'incomplete time trace')
    previous = 0.
    for timestamp, lr in trace:
        require(previous < wall and previous < timestamp < math.inf, 'wall trace order')
        fraction = previous / wall
        multiplier = (20 * fraction if fraction <= .05 else
                      .1 + .9 * math.cos(math.pi * (fraction-.05) / 1.9)**2)
        near(lr, cfg['lr'] * multiplier)
        previous = timestamp
    near(previous, end['train_s'])
    near(dev['before_last_s'], trace[-2][0] if len(trace)>1 else 0)
    near(dev['before_last_s'], end['prior_step_s'])
    near(dev['overshoot_s'], previous-wall)
    if dev['n_tokens'] == 321863:
        require(dev['repeated_targets'] == max(0, end['tokens'] - TRAIN_POSITIONS), 'train wrap')


def read_run(path):
    raw = Path(path).read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    require(rows[0]['event'] == 'start' and rows[-1]['event'] == 'end', 'incomplete log')
    start, end = rows[0], rows[-1]
    cfg = start['config']
    if start['data_sha256'] == 'f7da1626a1468f48f5897932eaa7fd68cb33fd40f5a3222ea3e6ff924dcc57c1' or 'graph' in start:
        verify(start, end)
    seq = cfg.get('seq', cfg['model'].get('seq', 256))
    size = seq * cfg['batch']
    wall = cfg.get('wall_s', 0)
    require(start['params'] == start['budget']['params'], 'parameter count')
    require(start['model_bytes'] == start['budget']['bytes'], 'byte count')
    require(start['step'] == start['train_s'] == 0, 'initial state')
    previous = elapsed = last_train = 0
    warmup = cfg.get('warmup', max(1, cfg['steps']//20))
    curve = []
    dev_lengths = None
    peaks = []
    for i, row in enumerate(rows):
        event, step = row['event'], row['step']
        require(row['tokens'] == step * size, 'token count')
        require(elapsed <= row['train_s'] < math.inf, 'clock')
        elapsed = row['train_s']
        if event == 'train':
            require(step > previous and row['n_tokens'] == size * (step - previous), 'step gap')
            near(row['ppl'], math.exp(row['nll_sum'] / row['n_tokens']))
            require(elapsed > last_train, 'nonpositive training interval')
            near(row['tokens_s'], row['n_tokens'] / (elapsed - last_train))
            last_train = elapsed
            if not wall:
                require(0 < warmup <= cfg['steps'] and step <= cfg['steps'], 'step schedule')
                if step <= warmup:
                    factor = step / warmup
                else:
                    phase = (step-warmup) / (cfg['steps']-warmup)
                    factor = .1 + .9 * math.cos(math.pi * phase / 2)**2
                near(row['lr'], cfg['lr'] * factor)
            peaks.append(row['peak_alloc'])
            previous = step
        else:
            require(step == previous, 'nontraining step')
            if event == 'dev':
                require(not curve or step > curve[-1]['step'], 'duplicate dev')
                lengths = tuple(d['n_tokens'] for d in row['docs'])
                require(dev_lengths is None or dev_lengths == lengths, 'dev document lengths changed')
                dev_lengths = lengths
                curve.append(dict(step=step, tokens=row['tokens'], seconds=elapsed,
                                  ppl=math.exp(evaluation(row))))
            elif event == 'resume':
                require(not wall and row['config'] == cfg and
                        row['data_sha256'] == start['data_sha256'], 'resume')
            else:
                require((i == 0 and event == 'start') or
                        (i == len(rows)-1 and event == 'end') or event == 'evolution', 'event')
    require(peaks and curve and curve[-1]['step'] == previous, 'terminal evaluation')
    terminal = next(row for row in reversed(rows) if row['event'] == 'dev')
    if wall:
        check_trace(terminal, end, cfg)
        for row in rows:
            if row['event'] == 'train':
                timestamp, lr = terminal['trace'][row['step'] - 1]
                near(row['train_s'], timestamp)
                near(row['lr'], lr)
        near(terminal['train_s'], elapsed)
        require(end['prior_step_s'] < wall <= elapsed and len(curve) == 1, 'wall budget')
        near(end['wall_overrun_s'], elapsed - wall)
    else:
        require(previous == cfg['steps'], 'token budget')
        interval = cfg.get('eval_every')
        if interval:
            require(type(interval) is int and interval > 0, 'dev interval')
            expected = [*range(interval, previous, interval), previous]
            require([p['step'] for p in curve] == expected, 'dev schedule')
    if "mean_tokens_s" in end:
        near(end["mean_tokens_s"], end['tokens']/elapsed)
    return dict(seed=cfg['seed'], config=cfg, data=start['data_sha256'],
                sha256=hashlib.sha256(raw).hexdigest(), curve=curve, docs=terminal['docs'],
                nll=evaluation(terminal), ppl=curve[-1]['ppl'], seconds=elapsed,
                tokens=end['tokens'], speed=end['tokens']/elapsed, peak=max(peaks),
                repeated=terminal.get('repeated_targets', 0),
                prior_step_s=end['prior_step_s'] if wall else None,
                overrun_s=end['wall_overrun_s'] if wall else None,
                budget=start['budget'], seq=seq, wall=wall,
                target_s=next((v['seconds'] for v in curve if v['ppl'] <= 50), None))


def intervals(delta, documents, counts):
    # Each column is a whole article. All seeds predict the same target tokens.
    # Averaging the paired sums across seeds before resampling is linear.
    n = len(delta)
    require(1 <= n <= len(CRITICAL), 'unsupported pair count')
    mean = fmean(delta)
    seed_ci = None
    if n > 1:
        width = CRITICAL[n-1] * stdev(delta) / math.sqrt(n)
        seed_ci = [mean-width, mean+width]
    diff = np.asarray(documents, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.int64)
    require(diff.shape == (n, len(counts)) and np.all(counts > 0), 'document matrix')
    for row, value in zip(diff, delta):
        near(float(row.sum() / counts.sum()), value)
    avg = diff.mean(axis=0)
    samples = []
    rng = np.random.default_rng(14007)
    for _ in range(100):
        indices = rng.integers(len(counts), size=(100, len(counts)))
        samples.extend(avg[indices].sum(axis=1) / counts[indices].sum(axis=1))
    doc_ci = np.quantile(samples, [.025, .975]).tolist()
    percent = lambda value: math.expm1(value)*100
    return dict(delta_nll=mean, delta_pct=percent(mean),
                seed_ci_pct=None if seed_ci is None else list(map(percent, seed_ci)),
                doc_ci_pct=list(map(percent, doc_ci)))


def paired(candidate, control):
    def index(runs):
        result = {r['seed']: r for r in runs}
        require(result and len(result) == len(runs), 'duplicate or missing seed')
        require(len({r['data'] for r in runs}) == 1, 'mixed datasets')
        return result

    a, b = index(candidate), index(control)
    require(a.keys() == b.keys(), 'unmatched seed')
    counts = [d['n_tokens'] for d in candidate[0]['docs']]
    delta, documents, pairs = [], [], []
    for seed in sorted(a):
        x, y = a[seed], b[seed]
        for run in (x, y):
            require([d['n_tokens'] for d in run['docs']] == counts, 'different dev documents')
            for key in ('data', 'seq', 'wall'):
                require(run[key] == candidate[0][key], key)
            require(run['config']['batch'] == candidate[0]['config']['batch'], 'batch')
            if not run['wall']:
                require(run['tokens'] == candidate[0]['tokens'], 'tokens')
        documents.append([p['nll_sum']-q['nll_sum'] for p, q in zip(x['docs'], y['docs'])])
        delta.append(x['nll'] - y['nll'])
        pairs.append(dict(seed=seed, candidate=x['ppl'], control=y['ppl'],
                          delta_pct=100*math.expm1(delta[-1]), speed_ratio=x['speed']/y['speed']))
    return dict(pairs=pairs, **intervals(delta, documents, counts),
                speed_ratio=math.exp(fmean(math.log(p['speed_ratio']) for p in pairs)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidate', nargs='+', required=True)
    parser.add_argument('--control', nargs='+', required=True)
    args = parser.parse_args()
    print(json.dumps(paired(list(map(read_run, args.candidate)),
                            list(map(read_run, args.control))), indent=2, allow_nan=False))
