"""Validate per-document NLL and target counts before releasing scores."""
import math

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

