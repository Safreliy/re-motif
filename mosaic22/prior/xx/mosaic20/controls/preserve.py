"""Nested lower-budget plans retaining every active full-budget expert."""
from .paired import size


def preserve(losses,full,budget):
    """Minimize added diagonal train SSE subject to unchanged active set.

    Each one-bit decrement saves 393216 bytes. No expert is upgraded or
    removed. DP chooses exactly the minimum number of decrements needed.
    """
    steps = max(0,(size(full)-budget+393215)//393216)
    if steps>sum(max(0,q-2) for q in full):
        raise ValueError('Budget cannot preserve all active experts')
    if not steps:
        return list(full)
    errors = {q:v.tolist() for q,v in losses.items()}
    candidates = {0:(0.,[])}
    for i,q in enumerate(full):
        if q<3:
            continue
        nxt = {}
        for n,(score,changes) in candidates.items():
            for cut in range(min(q-2,steps-n)+1):
                new = score+(errors[q-cut][i]-errors[q][i])
                if n+cut not in nxt or new<nxt[n+cut][0]:
                    nxt[n+cut]=(new,changes+[(i,q-cut)] if cut else changes)
        candidates=nxt
    result = list(full)
    for i,b in candidates[steps][1]:
        result[i]=b
    assert size(result)<=budget and size(result)==size(full)-393216*steps
    return result
