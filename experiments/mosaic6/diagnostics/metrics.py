"""Portable summaries shared by training-time diagnostics and offline checks."""
from collections import Counter, defaultdict
from math import log2
import numpy as np


def outcomes(base, changed, y):
    """Paired damage, positive when the original was more accurate."""
    a, b = np.asarray(base, np.float64), np.asarray(changed, np.float64)
    y = np.asarray(y)
    if a.shape != b.shape or y.shape != (len(a),) or a.ndim != 2 or len(a) == 0:
        raise ValueError("incompatible prediction arrays")
    if not (np.isfinite(a).all() and np.isfinite(b).all() and
            np.issubdtype(y.dtype, np.integer) and (y >= 0).all() and (y < a.shape[1]).all()):
        raise ValueError("invalid logits or local labels")

    def ce(z):
        return np.logaddexp.reduce(z, axis=1) - z[np.arange(len(y)), y]

    u, v = a.argmax(1), b.argmax(1)
    lost = int(((u == y) & (v != y)).sum())
    gained = int(((v == y) & (u != y)).sum())
    return dict(n=len(y), correct=int((u == y).sum()), lost=lost, gained=gained,
                flips=int((u != v).sum()), damage_pp=(lost-gained)*100/len(y),
                delta_ce=float((ce(b)-ce(a)).mean()),
                rms=float(np.mean((b-a)**2)**.5))


def routes(config, defs, tasks):
    """Expand all slots and report typed paths, references and spatial multiplicity.

    A path here selects residual vs branch at each merge, without enumerating
    kernel offsets, channels or the surrounding layer. Edges with zero skip
    carry no path. One spatial invocation returns G channels.
    """
    groups = config["width"] // config["group"]
    levels = config["levels"]
    records = {}
    for name, task in tasks.items():
        ids = task["map"]
        if len(ids) != levels*groups:
            raise ValueError("bad slot count")
        paths = Counter()
        refs = defaultdict(list)
        for i, q in enumerate(ids):
            level, group = divmod(i, groups)
            side = 16 if level < min(2, levels-1) else 8
            p, c = defs[q]["left"], defs[q]["right"]
            a, b = defs[p]["left"], defs[p]["right"]
            if defs[p]["kind"] != "P" or defs[q]["kind"] != "Q":
                raise ValueError("expected nested P,Q")
            for port, t in zip("ABCPQ", (a, b, c, p, q)):
                if t < 0 or (port in "ABC" and defs[t]["kind"] != "kernel"):
                    raise ValueError("bad child")
                refs[t].append([level, group, port, side])
            p_active = int(config["inner"] not in ("identity","silu_q"))
            q_active = int(config["inner"] not in ("identity","silu_p"))
            paths[p_active+q_active] += 1
            if config.get("skip", 1.0) != 0:
                paths[q_active] += 1
                paths[0] += 1

        def summary(entries):
            return dict(count=len(entries), spatial=sum(e[3]**2 for e in entries),
                        levels=sorted(set(e[0] for e in entries)),
                        scales=sorted(set(e[3] for e in entries)))

        counts = Counter(ids)
        records[name] = dict(slots=len(ids), distinct=len(counts),
                             entropy=-sum(n/len(ids)*log2(n/len(ids)) for n in counts.values()),
                             by_id={str(t): summary(refs[t]) for t in sorted(refs)},
                             paths={str(k): paths[k] for k in range(3)})
    return records
