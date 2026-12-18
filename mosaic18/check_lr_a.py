"""Audit logged LR and dev means of comparable step runs, including v1."""
import argparse
import json
import math
from pathlib import Path


def inspect(path):
    def read(s):
        return json.loads((path/s).read_text(encoding="utf8"))
    a, result = read('args.json'), read('result.json')
    steps = a['steps']
    assert result['step'] == steps and not a['seconds']
    assert result['tokens'] == steps*a['batch']*a['context']
    rows = [json.loads(l) for l in (path/'metrics.jsonl').read_text().splitlines()]
    assert [v['step'] for v in rows] == sorted({1, steps, *range(a['log_every'], steps+1, a['log_every'])})
    errors = []
    for row in rows:
        f = (row['step']-1)/steps
        expected = a['lr']*(min(1, (f+1/steps)/.05) if f < .05 else
                            .55+.45*math.cos(math.pi*(f-.05)/.95))
        errors.append(abs(row['lr']/expected-1))
    assert max(errors) < 1e-13  # cross-platform cosine rounding
    times = {v['step']: v['seconds'] for v in rows}
    means = {}
    docs = None
    for i in [*range(a['eval_every'] or steps, steps, a['eval_every'] or steps), steps]:
        d = read(f'dev_{i}.json') if i != steps else result['dev']
        signature = [(t['doc_id'],t['tokens']) for t in d['docs']]
        if docs is None:
            docs = signature
        assert docs == signature and sum(n for _,n in signature) == d['tokens']
        means[i] = sum(t['nll_sum'] for t in d['docs']) / d['tokens']
        assert math.isclose(math.exp(means[i]), d['ppl'], rel_tol=1e-10)
    if not a.get('probe_a'):
        for i,j in zip(means, list(means)[1:]):
            if times[i] <= 420 < times[j]:
                print(path.name, '420s bracket', i, j, times[i], times[j])
                means['420s'] = means[i]+(means[j]-means[i])*(420-times[i])/(times[j]-times[i])
                break
    a.setdefault("deterministic", False)  # v2 predates the optional deterministic mode
    for k in ('out', 'lr', 'ffn_lr', 'local_lr'):
        a.pop(k, None)
    print(path.name, 'max relative LR error', max(errors), 'dev PPL',
          {k: round(math.exp(v),6) for k,v in means.items()})
    return (a, result['files'], docs), means


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('candidate', type=Path)
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    x, u = inspect(args.candidate)
    y, v = inspect(args.reference)
    assert x == y and u.keys() == v.keys()
    print('PPL change (%)', {k: round(100*math.expm1(u[k]-v[k]),4) for k in u})


def interaction_dev(root):
    """Conditional paired dev document uncertainty at final step only."""
    import numpy as np
    signatures = []
    losses = []
    for run in ('m05', 'm075', 'n05', 'n075'):
        path = root/run
        (args, hashes, docs), _ = inspect(path)
        assert args.pop('variant') == ('bank:matrix' if run.startswith('m') else 'narrow')
        signatures.append((args, hashes, docs))
        d = json.loads((path/'result.json').read_text(encoding='utf8'))['dev']
        losses.append([r['nll_sum'] for r in d['docs']])
    assert all(s == signatures[0] for s in signatures)
    m, h, n, k = np.array(losses)
    contrast = (m-h)-(n-k)
    counts = np.array([length for _, length in docs])
    ids = np.random.default_rng(180701).integers(len(docs), size=(10000,len(docs)))
    boot = contrast[ids].sum(axis=1)/counts[ids].sum(axis=1)
    return contrast.sum()/counts.sum(), np.quantile(boot, [.025,.975])
