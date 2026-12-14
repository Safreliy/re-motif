"""Deployment bit budget. One shared header and library per homogeneous bundle."""
from itertools import product


def count(config, tasks=1):
    """Count the exact size of the packed model, including byte alignment."""
    d = config
    w, l, c = [d[k] for k in ("W", "L", "C")]
    h, f = d.get("hier", False), d.get("free", False)
    k = d["K"] if not f else 0
    m = d["M"] if h else 0
    r = d["route"]
    if (r not in ("fixed", "learned", "random") or h and f
            or min(w, l, c, tasks) < 1 or c > min(w, 256)
            or max(w, l, c, k, m, tasks) > 65535 or k < int(not f) or m < int(h)):
        raise ValueError("Invalid shape or flags")
    kb = (k - 1).bit_length() if k else 0
    mb = (m - 1).bit_length() if m else 0
    shared = dict(header=256, bank=64*k, definitions=4*m*kb)
    private = dict(classes=8*c, head=32*(w+1)*c if d.get("train_head", True) else 0,
                   routes=w*l*(0 if r == "fixed" else 2),
                   addresses=w*l*(mb if h else 4*kb), weights=256*w*l if f else 0)
    for part in (shared, private):
        part["padding"] = -sum(part.values()) % 8
    s, p = sum(shared.values()), sum(private.values())
    return dict(shared=s, per_task=p, total=s+tasks*p, detail=dict(shared=shared, per_task=private))


def match(base, tasks, widths, depths, banks, macros, *, hier=True, route="learned"):
    """Sort by absolute deployment gap, then closeness in width, depth, and bank."""
    budget = count(base, tasks)["total"]
    def candidates():
        for w, l, k, m in product(widths, depths, banks, macros):
            d = dict(base, W=w, L=l, K=k, M=m, hier=hier, route=route)
            cost = count(d, tasks)["total"]
            yield d, cost, cost-budget
    return sorted(candidates(), key=lambda x: (abs(x[2]), *(abs(x[0][i]-base[i]) for i in "WLK")))
