"""Q8. Fit-only matching of logical clients. The caller owns all mutations."""
import hashlib
import numpy as np
import torch
from torch.nn.functional import normalize


def _unit(t, n, dev):
    if t.ndim != 2 or len(t) != n or t.device != dev or not t.shape[1]:
        raise ValueError("expected one feature vector per logical client")
    t = t.float()
    if not torch.isfinite(t).all():
        raise ValueError("nonfinite signal")
    return normalize(t, dim=1)


def _links(t, n, dev):
    if t.device != dev or t.dtype != torch.long or t.shape != (len(t), 2):
        raise ValueError("expected int64 [edges,2] on client device")
    a = t.cpu().numpy()
    if a.size and (a.min() < 0 or a.max() >= n or np.unique(a).size != a.size):
        raise ValueError("invalid matching")
    return a


def _digest(a):
    return hashlib.sha256(a.astype("<i8", copy=False).tobytes()).hexdigest()


def _mean(x):
    return float(x.mean()) if len(x) else None


@torch.no_grad()
def pairs(features, gradients, count, seed, mode, previous=None):
    """Fixed count in shuffled panels. An old edge is forbidden except in hold.
    sham returns a proposed ranked matching, which the caller MUST discard.
    """
    n, dev = len(features), features.device
    if mode not in ("ranked", "random", "sham", "hold") or not 0 <= count <= n//2:
        raise ValueError("invalid mode or count")
    f = _unit(features, n, dev)
    g = None if gradients is None else _unit(gradients, n, dev)
    old = np.full(n, -1, np.int64)
    if previous is not None:
        a, b = _links(previous, n, dev).T
        old[a], old[b] = b, a
    if mode == "hold" and (previous is None or len(previous) != count):
        raise ValueError("hold requires exactly count previous pairs")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    # For odd n leave one random singleton. Avoid trapping a forbidden final pair.
    if n == 3 and old[perm[0]] == perm[1]:
        perm[[1, 2]] = perm[[2, 1]]
    used = n - n % 2
    panels = max(1, used // 32)
    sizes = [2 * len(x) for x in np.array_split(np.arange(used//2), panels)]
    width = max(sizes)
    idx = np.full((panels, width), -1, np.int64)
    pos = 0
    for row, size in zip(idx, sizes):
        row[:size] = perm[pos:pos+size]
        pos += size
    ids = torch.as_tensor(idx, device=dev)

    def gram(t):
        x = t[ids]
        return (x @ x.transpose(1, 2)).cpu().numpy()

    func = gram(f)
    grad = np.zeros_like(func) if g is None else gram(g)
    valid = np.triu((idx[:, :, None] >= 0) & (idx[:, None, :] >= 0), 1)
    excluded = valid & (old[idx][:, :, None] == idx[:, None, :])
    valid &= ~excluded
    compatible = valid & (func >= .25) & (grad >= 0.)
    merit = .75 * func + .25 * grad
    if mode == "random":
        merit = rng.random(merit.shape)
    merit[~valid] = -np.inf
    edges = []
    for row, scores, size in zip(idx, merit, sizes):
        active = set(range(size))
        while active:
            i, j = divmod(int(scores.argmax()), width)
            if not np.isfinite(scores[i, j]):
                if mode == "hold" or count == 0:
                    break
                raise ValueError("no new matching")
            if len(active) == 4:
                p, q = sorted(active - {i, j})
                if old[row[p]] == row[q]:
                    scores[i, j] = -np.inf
                    continue
            edges.append((scores[i, j], row[i], row[j]))
            active.difference_update((i, j))
            scores[[i, j], :] = -np.inf
            scores[:, [i, j]] = -np.inf
    edges.sort(key=lambda x: -x[0])
    picked = np.asarray([(i,j) for _,i,j in edges[:count]], dtype=np.int64).reshape(-1,2)
    if mode == "hold":
        picked = previous.cpu().numpy()
    result = torch.as_tensor(picked, device=dev)
    i, j = result.T
    fc = (f[i]*f[j]).sum(1).cpu().numpy()
    gc = np.zeros_like(fc) if g is None else (g[i]*g[j]).sum(1).cpu().numpy()
    return result, dict(mode=mode, seed=int(seed), clients=n, count=count,
                        rule="fixed_count", panel_hash=_digest(idx), pairs_hash=_digest(picked),
                        candidates=int(valid.sum()), excluded_previous=int(excluded.sum()),
                        diagnostic_pass=int(compatible.sum()), diagnostic_noop=not bool(compatible.any()),
                        diagnostic_reject=int(valid.sum()-compatible.sum()),
                        chosen_pass=int(((fc>=.25)&(gc>=0)).sum()),
                        function_cos=_mean(fc), gradient_cos=None if g is None else _mean(gc),
                        same_partner=int((old[picked[:,0]]==picked[:,1]).sum()))


@torch.no_grad()
def split_order(links, gradients, count, seed, mode):
    """Split most conflicting edges using unaggregated logical gradients."""
    if mode not in ("ranked", "random", "sham") or not 0 <= count <= len(links):
        raise ValueError("invalid split mode or count")
    arr = _links(links, len(gradients), gradients.device)
    g = _unit(gradients, len(gradients), gradients.device)
    i, j = links.T
    cos = (g[i]*g[j]).sum(1).cpu().numpy()
    order = np.random.default_rng(seed).permutation(len(arr))
    if mode != "random":
        order = order[np.argsort(cos[order], kind="stable")]
    chosen = order[:count]
    return torch.as_tensor(arr[chosen], device=g.device), dict(
        mode=mode, seed=int(seed), count=count, candidates=len(arr), rule="fixed_count",
        links_hash=_digest(arr), split_hash=_digest(arr[chosen]),
        mean_cos=_mean(cos), chosen_cos=_mean(cos[chosen]),
        conflicts=int((cos<0).sum()), chosen_conflicts=int((cos[chosen]<0).sum()))
