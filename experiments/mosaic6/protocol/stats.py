"""Preregistered VI statistics. Input scores are percentages, never logits."""
import numpy as np

REPEATS = 50_000
PRIMARY = ('inner', 'transfer_probe', 'transfer', 'interaction', 'forget_LC', 'forget_NC')
MAIN = ('LR', 'LC', 'NR', 'NC')


def _counts(rng, size, n):
    return rng.multinomial(size, np.ones(size) / size, size=n)


def _draw(rng, n, ns, no, nt, task, active):
    """One draw = multiplicities of entire clusters, same across methods."""
    seed = _counts(rng, ns, n)
    order = _counts(rng, no, n)
    category = _counts(rng, nt, n)
    weight = order[:, :, None] * active * category[:, task]
    count = weight.sum(axis=(1, 2))
    return seed, order, weight, count


def intervals(values, task, active, repeats=REPEATS):
    """values: s × order × position × contrasts. task indexes category in 0..J-1.

    Also calculate sensitivity using whole chains, including all their tasks.
    """
    ns, no, length, nc = values.shape
    if active.shape != (no, length) or task.shape != active.shape or not active.any():
        raise ValueError('mask/order shape or empty selection')
    if not np.isfinite(values[:, active, :]).all():
        raise ValueError('incomplete pairs')
    nt = length
    for row in task:
        if sorted(row.tolist()) != list(range(nt)):
            raise ValueError('not a permutation')
    values = np.where(active[None, :, :, None], values, 0)
    total = np.empty((repeats, nc))
    chains = np.empty_like(total)
    rng = np.random.Generator(np.random.PCG64(6006))
    # Fixed block count keeps bitwise sampling stable for all C100 comparisons.
    i = 0
    by_order = values.sum(axis=2)
    while i < repeats:
        n = min(repeats-i, 1024)
        seed, order, weight, count = _draw(rng, n, ns, no, nt, task, active)
        valid = count > 0
        val = np.einsum('bs,sopc,bop->bc', seed, values, weight)
        total[i:i+valid.sum()] = val[valid] / (count[valid, None]*ns)
        # Find a fresh draw for any degenerate, all-missing crossing.
        i += valid.sum()
    rng = np.random.Generator(np.random.PCG64(6006))
    for i in range(0, repeats, 1024):
        n = min(repeats-i, 1024)
        seed = _counts(rng, ns, n)
        order = _counts(rng, no, n)
        den = ns * (order @ active.sum(axis=1))
        if (den == 0).any():
            raise ValueError('empty order')
        chains[i:i+n] = np.einsum('bs,soc,bo->bc', seed, by_order, order) / den[:, None]
    q = np.quantile(total, [.025, .975, .05/12, 1-.05/12], axis=0)
    chain = np.quantile(chains, [.025, .975], axis=0)
    return q[:2].T, q[2:].T, chain.T


def _nullable(x):
    return np.where(np.isfinite(x), x.astype(object), None).tolist()


def effects(scores, sequences, *, external=False, repeats=REPEATS):
    """scores[method] holds probe/adapt [s,o,p] and matrix [s,o,i,j]."""
    tasks = sorted(set(sum(sequences, [])))
    task_id = np.array([[tasks.index(t) for t in row] for row in sequences])
    no, length = task_id.shape
    n = scores['LR']['probe'].shape[0]
    if external:
        task_id = np.zeros((no, 1), dtype=int)
        length = 1
    mask = np.ones_like(task_id, dtype=bool)
    if not external:
        mask[:, 0] = False
    p, a = [[scores[m][key] for m in MAIN] for key in ('probe', 'adapt')]
    for val in p + a:
        if val.shape != (n, no, length) or not np.isfinite(val).all():
            raise ValueError('incomplete main matrix')
    if not external:
        for arr in (p, a):
            for r, c in ((0, 1), (2, 3)):
                if not np.array_equal(arr[r][:, :, 0], arr[c][:, :, 0]):
                    raise ValueError('T1 does not match reset')
    contrasts = dict(inner=((a[2]-a[0]) + (a[3]-a[1]))/2,
                     transfer_probe=((p[3]-p[2]) + (p[1]-p[0]))/2,
                     transfer=((a[3]-a[2]) + (a[1]-a[0]))/2,
                     interaction=(a[3]-a[2]) - (a[1]-a[0]),
                     transfer_L=a[1]-a[0], transfer_N=a[3]-a[2],
                     transfer_probe_L=p[1]-p[0], transfer_probe_N=p[3]-p[2],
                     inner_R=a[2]-a[0], inner_C=a[3]-a[1],
                     interaction_probe=(p[3]-p[2]) - (p[1]-p[0]))
    out = _summarize(contrasts, task_id, mask, external, repeats)
    if not external:
        forgetting = {f'forget_{m}': forget(scores[m]['matrix']) for m in ('LC', 'NC')}
        out.update(_summarize(forgetting, task_id, mask[:, ::-1], False, repeats))
    return out


def _summarize(contrasts, task_id, mask, external, repeats):
    array = np.stack(list(contrasts.values()), axis=-1)
    ci95, adj, chain = intervals(array, task_id, mask, repeats)
    result = {}
    for i, (name, v) in enumerate(contrasts.items()):
        pooled = v[:, mask]
        record = dict(mean=float(pooled.mean()), ci95=ci95[i].tolist(),
                      chain95=chain[i].tolist(), by_seed=pooled.mean(axis=1).tolist(),
                      by_order=(np.where(mask, v, 0).mean(axis=0).sum(axis=1)/mask.sum(axis=1)).tolist())
        if name in PRIMARY and not external:
            record['adjusted'] = adj[i].tolist()
        if not external:
            mat = np.where(mask, v.mean(axis=0), np.nan)
            record['by_order_position'] = _nullable(mat)
            record['by_position'] = _nullable(mat.mean(axis=0))
        result[name] = record
    return result


def forget(matrix):
    """Return s × order × j, last task excluded."""
    length = matrix.shape[-1]
    if matrix.shape[-2] != length or length < 2:
        raise ValueError('expected a square continual matrix')
    lower = np.tri(length, dtype=bool)
    if not np.isfinite(matrix[:, :, lower]).all() or not np.isnan(matrix[:, :, ~lower]).all():
        raise ValueError('matrix must be exactly lower triangular, NaN above')
    out = np.full(matrix.shape[:2]+(length,), np.nan)
    for j in range(length-1):
        out[:, :, j] = matrix[:, :, j:-1, j].max(axis=2)-matrix[:, :, -1, j]
    return out


def method_summary(score, external=False):
    p, a = score['probe'], score['adapt']
    out = dict(probe=float(p.mean()), adapt=float(a.mean()))
    if not external:
        mat = score['matrix']
        if not np.array_equal(np.diagonal(mat, axis1=-2, axis2=-1), a):
            raise ValueError('diagonal mismatches adaptation')
        out.update(matrix=_nullable(mat.mean(axis=(0, 1))),
                   final=float(mat[:, :, -1].mean()),
                   forget=float(forget(mat)[:, :, :-1].mean()),
                   bwt=float((mat[:, :, -1, :-1]-a[:, :, :-1]).mean()),
                   probe_position=p.mean(axis=(0, 1)).tolist(),
                   adapt_position=a.mean(axis=(0, 1)).tolist(),
                   final_position=mat[:, :, -1].mean(axis=(0, 1)).tolist())
    return out
