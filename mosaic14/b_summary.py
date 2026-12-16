"""Recompute paired dev sensitivities from B probe v2; no model or corpus required."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def paired(rows, base, draws):
    """Token-weighted estimate, document resampling, identical draws for all contrasts."""
    counts = np.array([d['n_tokens'] for d in base], dtype=np.int64)
    delta = np.array([a['nll_sum'] - b['nll_sum'] for a, b in zip(rows,base)])
    estimate = delta.sum()/counts.sum()
    samples = delta[draws].sum(1)/counts[draws].sum(1)
    by_doc = delta/counts
    return dict(delta_nats=float(estimate), ppl_change_pct=100*math.expm1(estimate),
                ci95_doc_nats=np.quantile(samples,[.025,.975]).tolist(),
                positive_docs=int((delta>0).sum()),
                doc_sd_nats=float(by_doc.std(ddof=1)) if len(base)>1 else None)


def validate_reference(raw, start, dev):
    """Check both intact passes against the corresponding original dev documents."""
    if any(raw[key] != start[key] for key in ('config','graph','data_sha256')):
        raise ValueError('wrong probe checkpoint metadata')
    if dev['event'] != 'dev' or dev['step'] != raw['step']:
        raise ValueError('wrong dev reference step')
    prefix = dev['docs'][:raw['docs'] or None]
    for row in (raw['rows'][0],raw['rows'][-1]):
        if row['docs'] != prefix:
            raise ValueError('probe does not restore measured dev prefix')


def summarize(raw, repeats=4096):
    if raw.get('probe_version') != 2 or raw['split'] != 'dev':
        raise ValueError('expected dev probe v2')
    rows = raw['rows']
    if rows[0]['op'] != 'base' or rows[-1]['op'] != 'restored':
        raise ValueError('missing intact model')
    docs = rows[0]['docs']
    layout = [(d['id'], d['n_tokens']) for d in docs]
    if not docs or len(set(i for i,n in layout)) != len(docs) or min(n for i,n in layout) <= 0:
        raise ValueError('expected unique scored dev documents')
    draws = np.random.default_rng(14223).integers(len(docs), size=(repeats,len(docs)))
    scores, drops = [], {}
    for row in rows:
        current = row['docs']
        if [(d['id'],d['n_tokens']) for d in current] != layout:
            raise ValueError('unpaired documents')
        if (sum(n for i,n in layout) != row['n_tokens'] or
                not math.isclose(math.fsum(d['nll_sum'] for d in current),
                                 row['nll_sum'], rel_tol=1e-10)):
            raise ValueError('inconsistent totals')
        score = paired(current, docs, draws)
        if not math.isclose(score['delta_nats'], row['delta_nats'], abs_tol=1e-10):
            raise ValueError('inconsistent effect')
        if row['op']=='drop':
            drops[row['ids'][0]] = current
        scores.append(dict(op=row['op'], ids=row['ids'], **score))
    if set(drops) != set(range(8)) or abs(scores[-1]['delta_nats']) > 1e-6:
        raise ValueError('missing address or failed restoration')
    # Same position, width, gate, number of calls and stage, different contexts.
    contrasts = [dict(ids=[i,i+4], **paired(drops[i],drops[i+4],draws)) for i in range(4)]
    return dict(seed=raw['config']['seed'], step=raw['step'], n_docs=len(docs),
                n_tokens=rows[0]['n_tokens'], checkpoint_sha256=raw['checkpoint_sha256'],
                data_sha256=raw['data_sha256'], bootstrap_seed=14223, repeats=repeats,
                addresses=raw['graph']['addresses'], sensitivity=scores, contrasts=contrasts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path)
    parser.add_argument('--reference', type=Path, help='matching training metrics.jsonl')
    args = parser.parse_args()
    raw = json.loads(args.raw.read_text(encoding='utf8'))
    if args.reference:
        events = list(map(json.loads,args.reference.read_text(encoding='utf8').splitlines()))
        dev, = [e for e in events if e['event']=='dev' and e['step']==raw['step']]
        validate_reference(raw, events[0], dev)
    print(json.dumps(summarize(raw), indent=2, allow_nan=False))
